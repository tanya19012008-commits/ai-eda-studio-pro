import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import plotly.express as px
import os
import re
from google import genai
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score

load_dotenv()
st.set_page_config(page_title="AI EDA Studio Pro", layout="wide", page_icon="📊")

st.markdown("""
<style>
    .insight-box { 
        background-color: #1E293B; 
        color: #F8FAFC;
        border-left: 5px solid #38BDF8; 
        padding: 15px; 
        margin: 10px 0; 
        border-radius: 5px; 
    }
    .stButton>button { width: 100%; border-radius: 5px; }
</style>
""", unsafe_allow_html=True)

if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "generated_snippets" not in st.session_state: st.session_state.generated_snippets = []

with st.sidebar:
    st.title("🛠️ Studio Controls")
    
    server_api_key = ""
    try:
        server_api_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass
    if not server_api_key:
        server_api_key = os.getenv("GEMINI_API_KEY", "")

    user_api_key = st.sidebar.text_input(
        "Optional: Custom Gemini API Key",
        value="",
        type="password",
        help="Leave blank to use the built-in demo key."
    )
    api_key = user_api_key.strip() if user_api_key else server_api_key

    if server_api_key and not user_api_key:
        st.sidebar.success("✅ Demo AI Key Active")

    model_name = st.selectbox("Intelligence Model", ["gemini-3.5-flash-lite", "gemini-3-flash-preview"])
    
    st.divider()
    data_source = st.radio("Data Source", ["Seaborn Library", "Upload CSV"])
    if data_source == "Seaborn Library":
        dataset_names = sns.get_dataset_names()
        selected_name = st.selectbox("Choose Dataset", dataset_names, index=dataset_names.index("penguins") if "penguins" in dataset_names else 0)
        df_raw = sns.load_dataset(selected_name)
        current_dataset_key = f"seaborn_{selected_name}"
    else:
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded_file: 
            df_raw = pd.read_csv(uploaded_file)
            current_dataset_key = f"upload_{uploaded_file.name}"
        else: 
            st.info("Please upload a file.")
            st.stop()

    if "prev_dataset_key" not in st.session_state:
        st.session_state.prev_dataset_key = current_dataset_key
    elif st.session_state.prev_dataset_key != current_dataset_key:
        st.session_state.prev_dataset_key = current_dataset_key
        st.session_state["run_15_step"] = False
        st.session_state["run_executive_report"] = False
        st.session_state["step15_plan"] = ""
        st.session_state["prescriptive_plan"] = ""

    if "step15_plan" not in st.session_state:
        st.session_state["step15_plan"] = ""
    if "prescriptive_plan" not in st.session_state:
        st.session_state["prescriptive_plan"] = ""

    st.divider()
    target_var = st.selectbox("🎯 Target Variable", df_raw.columns, index=len(df_raw.columns)-1)
    df = df_raw.copy()

def run_ai_query(prompt, context_df=None):
    if not api_key: return "⚠️ Please provide an API key in the sidebar."
    client = genai.Client(api_key=api_key)
    metadata = f"Columns: {context_df.columns.tolist()}\n" if context_df is not None else ""
    try:
        response = client.models.generate_content(model=model_name, contents=f"{prompt}\n\nDATA CONTEXT:\n{metadata}")
        return response.text
    except Exception as e: return f"Error: {e}"

st.title("🚀 AI EDA Studio Pro")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Rows", df.shape[0])
k2.metric("Columns", df.shape[1])
k3.metric("Missing %", f"{(df.isnull().sum().sum() / df.size * 100):.1f}%")
k4.metric("Duplicates", df.duplicated().sum())
k5.metric("Numeric/Cat", f"{len(df.select_dtypes(include=[np.number]).columns)} / {len(df.select_dtypes(include=['object', 'category']).columns)}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🎨 Chart Studio", "🛡️ 15-Step Audit", "📈 4D Analysis", "💬 Ask Data", "📜 Code & Export"])

with tab1:
    st.header("Interactive Visual Explorer (12 Plotly Chart Types)")
    
    chart_types = [
        "Scatter Plot (with OLS Trendline)",
        "Bar Chart (Grouped / Stacked)",
        "Line Chart (Trend / Sequence)",
        "Box Plot (Outliers & Quartiles)",
        "Violin Plot (Density + Box)",
        "Histogram (with Marginal Box)",
        "Joint Distribution (Scatter + Marginals)",
        "Correlation Heatmap (Annotated)",
        "Pie / Donut Chart (Category Share)",
        "Sunburst Hierarchy Chart",
        "Treemap Breakdown",
        "3D Scatter Plot"
    ]
    
    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
    categorical_cols = list(df.select_dtypes(include=['object', 'category']).columns)
    all_cols = list(df.columns)

    c1, c2, c3, c4 = st.columns(4)
    chart_type = c1.selectbox("Chart Type", chart_types)
    
    x_ax, y_ax, hue, z_ax, path_cols = None, None, None, None, None

    if chart_type in ["Scatter Plot (with OLS Trendline)", "Line Chart (Trend / Sequence)", "Box Plot (Outliers & Quartiles)", "Violin Plot (Density + Box)", "Joint Distribution (Scatter + Marginals)"]:
        x_ax = c2.selectbox("X-Axis", all_cols, index=0)
        y_ax = c3.selectbox("Y-Axis", all_cols, index=min(1, len(all_cols) - 1))
        hue = c4.selectbox("Color (Hue)", [None] + all_cols)
    elif chart_type == "Bar Chart (Grouped / Stacked)":
        x_ax = c2.selectbox("X-Axis", all_cols)
        y_ax = c3.selectbox("Y-Axis (Optional Metric)", [None] + numeric_cols)
        hue = c4.selectbox("Color (Hue / Group)", [None] + all_cols)
    elif chart_type == "Histogram (with Marginal Box)":
        x_ax = c2.selectbox("X-Axis", numeric_cols if numeric_cols else all_cols)
        hue = c3.selectbox("Color (Hue)", [None] + all_cols)
    elif chart_type == "Correlation Heatmap (Annotated)":
        pass
    elif chart_type == "Pie / Donut Chart (Category Share)":
        x_ax = c2.selectbox("Category Column", categorical_cols if categorical_cols else all_cols)
        y_ax = c3.selectbox("Values (Numeric, Optional)", [None] + numeric_cols)
    elif chart_type in ["Sunburst Hierarchy Chart", "Treemap Breakdown"]:
        path_cols = c2.multiselect("Hierarchy Path (1-3 cols)", categorical_cols if categorical_cols else all_cols, default=categorical_cols[:2] if len(categorical_cols)>=2 else categorical_cols[:1])
        y_ax = c3.selectbox("Values (Numeric, Optional)", [None] + numeric_cols)
    elif chart_type == "3D Scatter Plot":
        x_ax = c2.selectbox("X-Axis", numeric_cols if numeric_cols else all_cols)
        y_ax = c3.selectbox("Y-Axis", numeric_cols if numeric_cols else all_cols)
        z_ax = c4.selectbox("Z-Axis", numeric_cols if numeric_cols else all_cols)
        hue = c1.selectbox("Color (Hue)", [None] + all_cols)
    
    if chart_type == "Scatter Plot (with OLS Trendline)":
        is_numeric_pair = x_ax in numeric_cols and y_ax in numeric_cols
        trend = "ols" if (x_ax != y_ax and is_numeric_pair) else None
        fig = px.scatter(df, x=x_ax, y=y_ax, color=hue, trendline=trend, template="plotly_white")
    elif chart_type == "Bar Chart (Grouped / Stacked)":
        fig = px.bar(df, x=x_ax, y=y_ax, color=hue, barmode="group", template="plotly_white")
    elif chart_type == "Line Chart (Trend / Sequence)":
        fig = px.line(df, x=x_ax, y=y_ax, color=hue, template="plotly_white")
    elif chart_type == "Box Plot (Outliers & Quartiles)":
        fig = px.box(df, x=x_ax, y=y_ax, color=hue, template="plotly_white")
    elif chart_type == "Violin Plot (Density + Box)":
        fig = px.violin(df, x=x_ax, y=y_ax, color=hue, box=True, points="all", template="plotly_white")
    elif chart_type == "Histogram (with Marginal Box)":
        fig = px.histogram(df, x=x_ax, color=hue, marginal="box", template="plotly_white")
    elif chart_type == "Joint Distribution (Scatter + Marginals)":
        fig = px.scatter(df, x=x_ax, y=y_ax, color=hue, marginal_x="histogram", marginal_y="violin", template="plotly_white")
    elif chart_type == "Correlation Heatmap (Annotated)":
        num_d = df.select_dtypes(include=[np.number])
        if not num_d.empty:
            fig = px.imshow(num_d.corr(), text_auto=".2f", color_continuous_scale='RdBu_r', template="plotly_white")
    elif chart_type == "Pie / Donut Chart (Category Share)":
        if x_ax:
            fig = px.pie(df, names=x_ax, values=y_ax if y_ax and y_ax!="None" else None, hole=0.4, template="plotly_white")
    elif chart_type == "Sunburst Hierarchy Chart":
        if path_cols:
            fig = px.sunburst(df, path=path_cols, values=y_ax if y_ax and y_ax!="None" else None, template="plotly_white")
    elif chart_type == "Treemap Breakdown":
        if path_cols:
            fig = px.treemap(df, path=path_cols, values=y_ax if y_ax and y_ax!="None" else None, template="plotly_white")
    elif chart_type == "3D Scatter Plot":
        if x_ax and y_ax and z_ax:
            fig = px.scatter_3d(df, x=x_ax, y=y_ax, z=z_ax, color=hue, template="plotly_white")
    
    if 'fig' in locals() and fig:
        st.plotly_chart(fig, use_container_width=True)
        if st.button("🤖 Interpret This Chart with AI"):
            with st.spinner("AI analyzing chart statistics..."):
                if chart_type == "Correlation Heatmap (Annotated)":
                    num_df = df.select_dtypes(include="number")
                    chart_summary = num_df.corr().round(2).to_string() if not num_df.empty else df.describe().to_string()
                elif isinstance(x_ax, str) and x_ax in df.columns:
                    if isinstance(y_ax, str) and y_ax in df.columns and pd.api.types.is_numeric_dtype(df[y_ax]):
                        chart_summary = df.groupby(x_ax, observed=False)[y_ax].describe().round(2).to_string()
                    else:
                        chart_summary = df[x_ax].value_counts().head(10).to_string()
                else:
                    chart_summary = df.describe(include="all").round(2).to_string()
                
                prompt = f"""
                Analyze the following chart and its underlying data summary. Do not ask for more data; provide your analysis directly based on these numbers.
                
                Chart Type: {chart_type}
                X-Axis: {x_ax}
                Y-Axis: {y_ax}
                Hue/Color: {hue}
                
                Underlying Data Summary:
                {chart_summary}
                
                Provide a structured 3-bullet interpretation:
                1. Key Pattern
                2. Anomaly/Outlier
                3. Business Takeaway
                """
                interpretation = run_ai_query(prompt, context_df=df)
                st.markdown(f"<div class='insight-box'>{interpretation}</div>", unsafe_allow_html=True)

with tab2:
    st.header("🛡️ Automated 15-Step EDA Pipeline")
    st.write("Execute a comprehensive, deterministic 15-step data audit organized across 4 rigorous stages.")
    
    selected_stage = st.radio(
        "Choose EDA Stage:",
        [
            "Complete 15-Step Audit",
            "Stage 1: Hygiene (Steps 1-4)",
            "Stage 2: Univariate (Steps 5-8)",
            "Stage 3: Bivariate (Steps 9-12)",
            "Stage 4: Outliers & AI (Steps 13-15)"
        ],
        horizontal=True,
        key="eda_stage_radio"
    )

    if selected_stage in ["Complete 15-Step Audit", "Stage 1: Hygiene (Steps 1-4)"]:
        st.subheader("--- Stage 1: Data Understanding & Hygiene (Steps 1–4) ---")
        st.markdown("### Step 1: Shape, Grain & Schema Inspection")
        st.write(f"**Takeaway:** Dataset contains **{df.shape[0]} rows** and **{df.shape[1]} columns**.")
        st.dataframe(pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str)}).T)

        st.markdown("### Step 2: Data Type & Memory Optimization Audit")
        dtype_counts = df.dtypes.astype(str).value_counts().reset_index()
        dtype_counts.columns = ['Data Type', 'Count']
        st.plotly_chart(px.bar(dtype_counts, x='Data Type', y='Count', title="Data Type Distribution", template="plotly_white"), use_container_width=True)
        st.write(f"**Takeaway:** Memory usage is **{df.memory_usage(deep=True).sum() / (1024**2):.2f} MB**.")

        st.markdown("### Step 3: Missing Value Matrix & Null % Audit")
        null_df = pd.DataFrame({'Missing Count': df.isnull().sum(), 'Missing %': (df.isnull().sum() / len(df)) * 100}).reset_index().rename(columns={'index': 'Column'})
        st.plotly_chart(px.bar(null_df, x='Column', y='Missing %', title="Missing % per Column", template="plotly_white"), use_container_width=True)
        st.write("**Takeaway:** Columns with missing values identified for imputation.")

        st.markdown("### Step 4: Duplicate & High-Cardinality Detection")
        cardinality = df.nunique().reset_index()
        cardinality.columns = ['Column', 'Unique Count']
        st.plotly_chart(px.bar(cardinality, x='Column', y='Unique Count', title="Feature Cardinality", template="plotly_white"), use_container_width=True)
        st.write(f"**Takeaway:** Found **{df.duplicated().sum()} duplicate rows**.")

    if selected_stage in ["Complete 15-Step Audit", "Stage 2: Univariate (Steps 5-8)"]:
        st.subheader("--- Stage 2: Univariate Distributions (Steps 5–8) ---")
        st.markdown("### Step 5: Parametric & Non-Parametric Summary Statistics")
        desc = df.describe(include='all').T
        if '25%' in desc.columns and '75%' in desc.columns: desc['IQR'] = desc['75%'] - desc['25%']
        st.dataframe(desc)
        st.write("**Takeaway:** Summary stats establish parametric and non-parametric baselines.")

        st.markdown("### Step 6: Skewness & Kurtosis Normality Check")
        num_df = df.select_dtypes(include=[np.number])
        if not num_df.empty:
            skew_vals = num_df.skew().reset_index()
            skew_vals.columns = ['Feature', 'Skewness']
            fig6 = px.bar(skew_vals, x='Feature', y='Skewness', title="Numeric Feature Skewness", template="plotly_white")
            fig6.add_hline(y=1, line_dash="dash", line_color="red")
            fig6.add_hline(y=-1, line_dash="dash", line_color="red")
            st.plotly_chart(fig6, use_container_width=True)
            st.write("**Takeaway:** Features exceeding +/-1 skewness require transformation.")

        st.markdown("### Step 7: Primary Target Distribution")
        if target_var in df.columns:
            st.plotly_chart(px.histogram(df, x=target_var, marginal="box", title=f"Distribution of Target: {target_var}", template="plotly_white"), use_container_width=True)
            st.write(f"**Takeaway:** Target variable `{target_var}` distribution highlights central tendency.")

        st.markdown("### Step 8: Categorical Frequency & Imbalance Audit")
        cat_cols_list = df.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols_list) > 0:
            sel_cat = st.selectbox("Select Categorical Feature", cat_cols_list)
            cat_freq = df[sel_cat].value_counts().reset_index()
            cat_freq.columns = [sel_cat, 'Count']
            st.plotly_chart(px.bar(cat_freq, x=sel_cat, y='Count', title=f"Frequency of {sel_cat}", template="plotly_white"), use_container_width=True)
            st.write(f"**Takeaway:** Category distributions for `{sel_cat}` reveal class balance.")

    if selected_stage in ["Complete 15-Step Audit", "Stage 3: Bivariate (Steps 9-12)"]:
        st.subheader("--- Stage 3: Bivariate & Multivariate Discovery (Steps 9–12) ---")
        st.markdown("### Step 9: Numeric Correlation Matrix")
        num_df = df.select_dtypes(include=[np.number])
        if num_df.shape[1] > 1:
            st.plotly_chart(px.imshow(num_df.corr(), text_auto=True, aspect="auto", color_continuous_scale='RdBu_r', title="Pearson Correlation Matrix"), use_container_width=True)
            st.write("**Takeaway:** Correlation heatmap highlights multi-collinearity.")

        st.markdown("### Step 10: Top Correlated Feature Pair Relationship")
        if num_df.shape[1] > 1:
            corr_unstack = num_df.corr().abs().unstack()
            corr_unstack = corr_unstack[corr_unstack < 1.0].sort_values(ascending=False)
            if not corr_unstack.empty:
                top_pair = corr_unstack.index[0]
                st.plotly_chart(px.scatter(df, x=top_pair[0], y=top_pair[1], trendline="ols", title=f"Top Correlated Pair: {top_pair[0]} vs {top_pair[1]}", template="plotly_white"), use_container_width=True)
                st.write(f"**Takeaway:** Features `{top_pair[0]}` and `{top_pair[1]}` exhibit the highest correlation.")

        st.markdown("### Step 11: Category vs. Numeric Group Comparison")
        cat_cols_list = df.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols_list) > 0 and num_df.shape[1] > 0:
            st.plotly_chart(px.box(df, x=cat_cols_list[0], y=num_df.columns[0], color=cat_cols_list[0], title=f"{num_df.columns[0]} across {cat_cols_list[0]}", template="plotly_white"), use_container_width=True)
            st.write("**Takeaway:** Group comparisons show variance across categorical segments.")

        st.markdown("### Step 12: Multivariate Segmentation")
        if num_df.shape[1] >= 3:
            st.plotly_chart(px.scatter_matrix(df, dimensions=list(num_df.columns[:3]), color=target_var if target_var in df.columns else None, template="plotly_white"), use_container_width=True)
            st.write("**Takeaway:** Scatter matrix reveals multi-dimensional clusters.")

    if selected_stage in ["Complete 15-Step Audit", "Stage 4: Outliers & AI (Steps 13-15)"]:
        st.subheader("--- Stage 4: Diagnostics, Outliers & Readiness (Steps 13–15) ---")
        st.markdown("### Step 13: Automated IQR & Z-Score Outlier Detector")
        outlier_summary = {}
        for col in num_df.columns:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            outlier_summary[col] = len(df[(df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)])
        st.dataframe(pd.DataFrame(list(outlier_summary.items()), columns=['Feature', 'Outlier Count (IQR Rule)']))
        st.write("**Takeaway:** Outlier counts per feature computed via 1.5*IQR rule.")

        st.markdown("### Step 14: Multicollinearity & Redundant Feature Check")
        if num_df.shape[1] > 1:
            high_corr = []
            corr_mat = num_df.corr().abs()
            for i in range(len(corr_mat.columns)):
                for j in range(i):
                    if corr_mat.iloc[i, j] > 0.80: high_corr.append((corr_mat.index[i], corr_mat.columns[j], corr_mat.iloc[i, j]))
            if high_corr: st.warning(f"Found {len(high_corr)} highly correlated feature pairs (|r| > 0.80): {high_corr}")
            else: st.info("No severe multicollinearity (|r| > 0.80) detected.")
            st.write("**Takeaway:** Redundant features identified to prevent overfitting.")

        st.markdown("### Step 15: AI Executive Action Plan & Feature Engineering")
        if st.button("Generate AI Action Plan", key="btn_step15_ai"):
            if not api_key:
                st.warning("⚠️ Please provide an API key in the sidebar.")
            else:
                with st.spinner("Gemini is synthesizing 15-step audit findings..."):
                    client = genai.Client(api_key=api_key)
                    schema_info = f"Columns & Types:\n{df.dtypes.to_dict()}\n"
                    null_info = f"Null Counts:\n{df.isnull().sum().to_dict()}\n"
                    corr_info = f"Correlations:\n{num_df.corr().to_string() if not num_df.empty else 'N/A'}\n"
                    prompt = f"Based on this dataset schema:\n{schema_info}\nNull counts:\n{null_info}\nCorrelations:\n{corr_info}\nGenerate a structured 5-point Data Cleaning, Feature Engineering, and Modeling Readiness executive action plan."
                    try:
                        response = client.models.generate_content(model=model_name, contents=prompt)
                        st.session_state["step15_plan"] = response.text
                    except Exception as e:
                        st.error(f"Error: {e}")

        if st.session_state.get("step15_plan"):
            st.markdown(f'<div style="background-color: #1E293B; color: #F8FAFC; padding: 16px; border-left: 4px solid #38BDF8; border-radius: 8px;"><h4>🚀 AI Executive Action Plan</h4>{st.session_state["step15_plan"]}</div>', unsafe_allow_html=True)


with tab3:
    st.header("💎 The Four Dimensions of Analysis")
    
    # Dimension 1: Descriptive Analytics ("What happened?")
    st.subheader("### 1. Descriptive Analytics: What Happened?")
    d1, d2, d3 = st.columns(3)
    d1.metric("Total Rows", df.shape[0])
    if target_var in df.columns:
        if pd.api.types.is_numeric_dtype(df[target_var]):
            d2.metric(f"Target Mean ({target_var})", f"{df[target_var].mean():.2f}")
        else:
            mode_val = df[target_var].mode()
            mode_str = str(mode_val[0]) if not mode_val.empty else "N/A"
            d2.metric(f"Target Mode ({target_var})", mode_str)
        top_cat_count = df[target_var].value_counts().iloc[0] if not df[target_var].empty else 0
        d3.metric("Top Category Count", top_cat_count)
        st.plotly_chart(px.histogram(df, x=target_var, title=f"Distribution of {target_var}", template="plotly_white"), use_container_width=True)
    else:
        d2.metric("Target Mean", "N/A")
        d3.metric("Top Category Count", "N/A")

    st.divider()

    # Dimension 2: Diagnostic Analytics ("Why did it happen?")
    st.subheader("### 2. Diagnostic Analytics: Why Did It Happen?")
    num_df_d = df.select_dtypes(include=[np.number])
    if target_var in df.columns and not num_df_d.empty:
        target_numeric, _ = pd.factorize(df[target_var]) if not pd.api.types.is_numeric_dtype(df[target_var]) else (df[target_var], None)
        corrs = {col: df[col].corr(pd.Series(target_numeric)) for col in num_df_d.columns if col != target_var}
        corr_series = pd.Series(corrs).dropna().abs().sort_values(ascending=False).head(10)
        
        if not corr_series.empty:
            top_driver, top_driver_val = corr_series.index[0], corr_series.iloc[0]
            diag_df = pd.DataFrame({"Feature": corr_series.index, "Absolute Correlation": corr_series.values})
            fig_diag = px.bar(diag_df, x="Absolute Correlation", y="Feature", orientation='h', title=f"Top Statistical Drivers of {target_var}", template="plotly_white")
            fig_diag.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig_diag, use_container_width=True)
            st.write(f"**Takeaway:** The primary statistical driver of `{target_var}` is **{top_driver}** with an absolute correlation coefficient of **{top_driver_val:.2f}**. Changes in this feature strongly co-occur with variations in the target.")
        else:
            st.info("Insufficient numeric features for diagnostic correlation analysis.")
    else:
        st.info("Target variable or numeric features missing for diagnostic analysis.")

    st.divider()

    # Dimension 3: Predictive Analytics ("What is likely to happen?")
    st.subheader("### 3. Predictive Analytics: What Is Likely to Happen?")
    if target_var in df.columns:
        ml_df = df.dropna(subset=[target_var]).copy()
        ml_df = ml_df[ml_df.isnull().mean()[ml_df.isnull().mean() <= 0.5].index]
        for col in ml_df.columns:
            if pd.api.types.is_numeric_dtype(ml_df[col]): ml_df[col] = ml_df[col].fillna(ml_df[col].median())
            else: ml_df[col] = ml_df[col].astype(str).replace(["nan", "None", "<NA>"], "Missing")

        X, y = pd.get_dummies(ml_df.drop(columns=[target_var]), drop_first=True), ml_df[target_var]
        if not X.empty and len(y) > 5:
            is_clf = (not pd.api.types.is_numeric_dtype(y)) or (y.nunique() <= 10)
            if is_clf and not pd.api.types.is_numeric_dtype(y): y, _ = pd.factorize(y)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
            model = RandomForestClassifier(n_estimators=50, random_state=42) if is_clf else RandomForestRegressor(n_estimators=50, random_state=42)
            model.fit(X_tr, y_tr)
            score = accuracy_score(y_te, model.predict(X_te)) if is_clf else r2_score(y_te, model.predict(X_te))
            st.metric("Baseline ML Model Score (Accuracy / R²)", f"{score:.2%}" if is_clf else f"{score:.4f}")

            importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
            fig_pred = px.bar(pd.DataFrame({"Feature": importances.index, "Importance": importances.values}), x="Importance", y="Feature", orientation='h', title="Top 10 Predictive Features", template="plotly_white")
            fig_pred.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig_pred, use_container_width=True)
        else: st.info("Not enough valid data rows or features for machine learning modeling.")
    else: st.info("Target variable not set.")

    st.divider()

    # Dimension 4: Prescriptive Analytics ("What should we do?")
    st.subheader("### 4. Prescriptive Analytics: What Should We Do?")
    if st.button("Generate Strategic Action Plan", key="btn_4d_prescriptive"):
        if not api_key: st.warning("⚠️ Please provide an API key in the sidebar.")
        else:
            with st.spinner("Gemini generating prescriptive action plan..."):
                client = genai.Client(api_key=api_key)
                prompt = f"Based on the 4D Analysis for target variable '{target_var}', generate a concrete, actionable prescriptive business strategy and operational recommendations."
                try:
                    response = client.models.generate_content(model=model_name, contents=prompt)
                    st.session_state["prescriptive_plan"] = response.text
                except Exception as e: st.error(f"Error: {e}")

    if st.session_state.get("prescriptive_plan"):
        st.markdown(f'<div style="background-color: #1E293B; color: #F8FAFC; padding: 16px; border-left: 4px solid #38BDF8; border-radius: 8px;"><h4>🎯 Prescriptive Strategic Action Plan</h4>{st.session_state["prescriptive_plan"]}</div>', unsafe_allow_html=True)

with tab4:
    st.header("💬 Conversational AI Analyst")
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]): st.markdown(msg["content"])
    if query := st.chat_input("Ask about your data..."):
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"): st.markdown(query)
        with st.chat_message("assistant"):
            response = run_ai_query(query, context_df=df)
            st.markdown(response)
            py_snippets = re.findall(r'```python\s*(.*?)```', response, re.DOTALL)
            py_snippets += re.findall(r'```py\s*(.*?)```', response, re.DOTALL)
            for snip in py_snippets:
                if snip.strip() not in st.session_state.generated_snippets:
                    st.session_state.generated_snippets.append(snip.strip())
        st.session_state.chat_history.append({"role": "assistant", "content": response})

with tab5:
    st.header("📜 Script & Report Repository")
    st.write("Access, preview, and download reproducible Python EDA/ML scripts and executive Markdown reports.")

    st.subheader("1. Complete Reproducible Python EDA & ML Script (.py)")
    dataset_label = selected_name if data_source == "Seaborn Library" else (uploaded_file.name if uploaded_file else "dataset")
    load_stmt = f'df = sns.load_dataset("{selected_name}")' if data_source == "Seaborn Library" else f'df = pd.read_csv("{uploaded_file.name if uploaded_file else "data.csv"}")'
    
    full_py_script = f'''# Complete Reproducible Python EDA & ML Script
# Dataset: {dataset_label} | Target: {target_var}

import pandas as pd
import numpy as np
import seaborn as sns
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score

print("1. Loading Dataset...")
{load_stmt}

print("2. Automated 15-Step EDA Summary...")
print(f"Shape: {{df.shape}}")
print(f"Missing:\\n{{df.isnull().sum()}}")
print(f"Duplicates: {{df.duplicated().sum()}}")

num_df = df.select_dtypes(include=[np.number])
if not num_df.empty:
    print(f"Summary:\\n{{df.describe(include='all')}}")
    print(f"Skewness:\\n{{num_df.skew()}}")
    print(f"Correlation:\\n{{num_df.corr()}}")

print("3. Interactive Plotly Visualizations...")
px.histogram(df, x="{target_var}", marginal="box").write_html("{dataset_label}_{target_var}_dist.html")
if not num_df.empty and num_df.shape[1] > 1:
    px.imshow(num_df.corr(), text_auto=".2f").write_html("{dataset_label}_corr.html")

print("4. Baseline Machine Learning Model Training...")
ml_df = df.dropna(subset=["{target_var}"]).copy()
for col in ml_df.columns:
    if pd.api.types.is_numeric_dtype(ml_df[col]): ml_df[col] = ml_df[col].fillna(ml_df[col].median())
    else: ml_df[col] = ml_df[col].astype(str).fillna("Missing")

X = pd.get_dummies(ml_df.drop(columns=["{target_var}"]), drop_first=True)
y = ml_df["{target_var}"]
is_clf = (not pd.api.types.is_numeric_dtype(y)) or (y.nunique() <= 10)
if is_clf and not pd.api.types.is_numeric_dtype(y): y, _ = pd.factorize(y)

if not X.empty and len(y) > 5:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42) if is_clf else RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    if is_clf: print(f"Accuracy: {{accuracy_score(y_te, preds):.4f}}")
    else: print(f"R2: {{r2_score(y_te, preds):.4f}}")
    print("Feature Importances:\\n", pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(10))
'''

    snippets = st.session_state.get("generated_snippets", [])
    if snippets:
        full_py_script += "\n\n# --- Custom AI Chat Python Snippets ---\n"
        for i, snip in enumerate(snippets, 1): full_py_script += f"\n# Snippet {i}\n{snip}\n"

    with st.expander("Preview Complete Reproducible Python Script (.py)", expanded=True):
        st.code(full_py_script, language="python")
    
    st.download_button("Download Complete EDA & ML Script (.py)", data=full_py_script, file_name=f"{dataset_label.replace('.csv','')}_eda_pipeline.py", mime="text/x-python")
    st.divider()

    st.subheader("2. Executive Markdown Report Export (.md)")
    missing_pct = (df.isnull().sum().sum() / df.size * 100) if df.size > 0 else 0.0
    exec_report_md = f"""# Executive Analysis Report

**Dataset:** `{dataset_label}`  
**Target Variable:** `{target_var}`  
**Generated Date:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}  

---

## 1. Dataset Overview & Key Performance Indicators (KPIs)
- **Total Rows:** {df.shape[0]:,}
- **Total Columns:** {df.shape[1]:,}
- **Missing Data Percentage:** {missing_pct:.2f}%
- **Duplicate Rows:** {df.duplicated().sum():,}
- **Numeric Features:** {len(df.select_dtypes(include=[np.number]).columns)}
- **Categorical Features:** {len(df.select_dtypes(include=['object', 'category']).columns)}

---

## 2. Statistical Summary
```text
{df.describe(include='all').to_string()}
```

---

## 3. Automated 15-Step EDA Action Plan (AI Synthesis)
{st.session_state.get("step15_plan", "Not yet generated. Please run the 15-Step Audit AI Action Plan in Tab 2.")}

---

## 4. Prescriptive Business Strategy (4D Analysis)
{st.session_state.get("prescriptive_plan", "Not yet generated. Please generate the strategic action plan in Tab 3.")}

---
*Report compiled and generated by AI EDA Studio Pro.*
"""

    with st.expander("Preview Executive Analysis Report (.md)"):
        st.markdown(exec_report_md)
        st.code(exec_report_md, language="markdown")

    st.download_button("Download Executive Report (.md)", data=exec_report_md, file_name=f"{dataset_label.replace('.csv','')}_executive_report.md", mime="text/markdown")
