# James Wang
# 21177183
# NE 111

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import (
    norm, gamma, weibull_min, t, uniform, expon, 
    lognorm, rayleigh, genextreme, beta,
)

# --- 1. CONFIGURATION & STYLE ---
st.set_page_config(
    layout="wide", 
    page_title="Distribution Fitter - NE 111 Project",
    page_icon=""
)

# Apply a professional plot style
plt.style.use('ggplot')

# Define the distributions
DISTRIBUTIONS = {
    "Normal": norm,
    "Gamma": gamma,
    "Weibull (Min)": weibull_min,
    "Student's t": t,
    "Uniform": uniform,
    "Exponential": expon,
    "Log-Normal": lognorm,
    "Rayleigh": rayleigh,
    "Gen. Extreme Value": genextreme,
    "Beta": beta
}

# --- 2. HELPER FUNCTIONS ---

def get_data_from_input():
    """Handles data input via text or CSV."""
    st.markdown("### 1. Upload or Enter Data")
    
    # Using an expander to keep the top of the page clean
    with st.expander("📂 Open Data Import Options", expanded=True):
        tab1, tab2 = st.tabs(["📋 Manual Entry", "📁 CSV Upload"])
        data = None

        with tab1:
            st.caption("Paste data points separated by commas, spaces, or new lines.")
            manual_data = st.text_area(
                "Input Area", 
                "1.2, 2.5, 3.1, 4.0, 4.5, 5.1, 5.2, 5.8, 6.0, 6.2, 7.0, 7.5, 8.0, 9.1, 10.0",
                height=100
            )
            if manual_data:
                try:
                    data = np.array([float(x) for x in manual_data.replace(',', ' ').split() if x])
                except ValueError:
                    st.error("🚨 Invalid input. Please ensure all entries are numerical.")
                    return None

        with tab2:
            uploaded_file = st.file_uploader("Upload CSV (First column used)", type=['csv'])
            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file, header=None)
                    data = df.iloc[:, 0].to_numpy() 
                except Exception as e:
                    st.error(f"🚨 Error reading file: {e}")
                    return None
        
        return data

def display_metrics(sse, avg_error):
    """Displays metrics in a clean row."""
    st.markdown("### 3. Fit Quality")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Sum of Squared Errors (SSE)", f"{sse:.4e}", delta_color="inverse")
    with col2:
        st.metric("Avg Absolute Error", f"{avg_error:.4e}", delta_color="inverse")

def plot_results(data, fitted_dist, params):
    """Plots the histogram and PDF with enhanced styling."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # 1. Plot Histogram
    count, bins, _ = ax.hist(data, bins=30, density=True, label='Data', alpha=0.6, color='#3498db', edgecolor='white')
    
    # 2. Plot PDF
    xmin, xmax = data.min(), data.max()
    x = np.linspace(xmin, xmax, 200)
    pdf_curve = fitted_dist.pdf(x, *params)
    
    ax.plot(x, pdf_curve, 'r-', lw=3, label=f'Fit: {fitted_dist.name}')
    # Fill under the curve for a nice visual effect
    ax.fill_between(x, pdf_curve, color='red', alpha=0.1)

    ax.set_title(f"Fit Results: {fitted_dist.name.capitalize()}", fontsize=14)
    ax.set_xlabel("Value")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    
    return fig, bins

# --- 3. MAIN APP LOGIC ---

def main():
    st.title("Statistical Distribution Fitter")
    st.markdown("""
    This tool helps you fit empirical data to theoretical distributions using **MLE (Maximum Likelihood Estimation)** or manual parameter adjustment. This is my NE 111 Programming Project, made by James Wang with the assistance of AI.
    """)
    st.divider()

    # --- STEP 1: GET DATA ---
    data = get_data_from_input()
    
    if data is not None and len(data) > 0:
        # Show stats in a small collapsed section
        with st.expander("📊 View Data Statistics"):
            st.dataframe(pd.Series(data).describe().to_frame().T)

        # --- SIDEBAR: CONTROLS ---
        with st.sidebar:
            st.header("⚙️ Configuration")
            st.info("Adjust your fitting parameters here.")
            
            selected_dist_name = st.selectbox(
                "Select Distribution", 
                options=list(DISTRIBUTIONS.keys())
            )
            selected_dist_obj = DISTRIBUTIONS[selected_dist_name]
            
            st.divider()
            
            fitting_method = st.radio(
                "Fitting Method",
                options=["Auto Fit (MLE)", "Manual Fit"],
                index=0
            )

            params = None

            if fitting_method == "Auto Fit (MLE)":
                try:
                    with st.spinner(f"Fitting {selected_dist_name}..."):
                        params = selected_dist_obj.fit(data)
                    st.success("Fits calculated!")
                except Exception as e:
                    st.error(f"Fit failed: {e}")

            elif fitting_method == "Manual Fit":
                st.subheader("Adjust Parameters")
                
                # Logic to handle variable number of shape parameters
                num_shape_params = selected_dist_obj.numargs 
                manual_params = []
                
                # Shape parameters
                for i in range(num_shape_params):
                    val = st.slider(f"Shape {i+1}", 0.1, 10.0, 1.0, 0.1, key=f"s{i}")
                    manual_params.append(val)
                
                # Loc and Scale (Standard for all)
                loc = st.slider("Location (loc)", float(data.min()), float(data.max()), float(data.mean()), 0.1)
                scale = st.slider("Scale", 0.1, float(data.std()*3), float(data.std()), 0.1)
                
                params = tuple(manual_params) + (loc, scale)

        # --- MAIN AREA: RESULTS ---
        if params:
            st.markdown("### 2. Visualization")
            
            # Draw Plot
            fig, bins = plot_results(data, selected_dist_obj, params)
            st.pyplot(fig)
            plt.close(fig) # saves memory apparently

            # Calculate Metrics
            bin_centers = (bins[:-1] + bins[1:]) / 2
            hist_heights, _ = np.histogram(data, bins=bins, density=True)
            
            pdf_at_bins = selected_dist_obj.pdf(bin_centers, *params)
            sse = np.sum((hist_heights - pdf_at_bins)**2)
            avg_error = np.mean(np.abs(hist_heights - pdf_at_bins))

            # Show Metrics
            display_metrics(sse, avg_error)
            
            # Show Parameters nicely
            st.markdown("#### Fitted Parameters")
            st.code(str(params), language="python")

if __name__ == "__main__":
    main()