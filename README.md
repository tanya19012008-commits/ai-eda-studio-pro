https://ai-eda-studio-pro.streamlit.app/
# 📊 AI EDA Studio Pro

An interactive, end-to-end **Exploratory Data Analysis (EDA) & Machine Learning web application** built with **Python, Streamlit, Plotly, Scikit-Learn, and Google Gemini API**. Designed to compress hours of repetitive data profiling, visualization, and baseline modeling into seconds.
---
## ✨ Key Features

* **Dual Data Ingestion:** Instantly explore all **20+ built-in Seaborn datasets** (`penguins`, `titanic`, `tips`, `iris`, etc.) or upload custom **CSV / Excel** files with dynamic sidebar slicing.

* **12-Chart Interactive Studio:** Build interactive Plotly visualizations (Scatter with OLS Trendline, Violin, Box, Sunburst, Treemap, Joint Marginals, Annotated Correlation Heatmap, 3D Scatter, and more) with one-click **AI Chart Interpretation**.

* **Automated 15-Step EDA Pipeline:** Structured 4-stage diagnostic workflow covering:
  * *Stage 1 (Hygiene):* Shape, data types, memory audit, null matrix, and cardinality.
  * *Stage 2 (Univariate):* Parametric/non-parametric stats, skewness/kurtosis normality, and class balance.
  * *Stage 3 (Bivariate):* Pearson/Spearman correlations, top feature pairs, and multivariate segmentation.
  * *Stage 4 (Readiness):* Automated IQR outlier detection, multicollinearity checks, and an **AI Executive Action Plan**.

* **Four Dimensions of Data Analysis:**
  1. **Descriptive:** KPI cards and target distribution breakdowns.
  2. **Diagnostic:** Ranked statistical driver analysis.
  3. **Predictive:** Live **Scikit-Learn Random Forest** baseline classifier/regressor with accuracy/R² scoring and Top-10 Feature Importance rankings.
  4. **Prescriptive:** AI-generated strategic recommendations grounded in diagnostic and ML findings.
* **Reproducible Code & Report Export:** Export standalone `.py` analysis pipelines and executive `.md` reports directly from the browser.
---
## 🛠️ Tech Stack

* **Frontend & App Framework:** Streamlit
* **Data Manipulation & Stats:** Pandas, NumPy, SciPy, Seaborn
* **Interactive Visualizations:** Plotly Express
* **Machine Learning:** Scikit-Learn (`RandomForestClassifier` / `RandomForestRegressor`)
* **AI Synthesis:** Google GenAI SDK (`gemini-3.5-flash-lite`)
---
## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/tanya19012008-commits/ai-eda-studio-pro.git
   cd ai-eda-studio-pro
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the app:**
   ```bash
   streamlit run app.py
   ```
4. Enter your free **Google AI Studio API Key** ('AIzaSy...') in the sidebar to unlock AI interpretations and prescriptive reports.
