# 🎯 Customer Segmentation Studio — K-Means Clustering

An interactive **Customer Segmentation Studio** built with Streamlit and K-Means clustering. Explore customer groups, compare spending behaviour, inspect clustering quality, and predict the segment of a new customer.

| Live Demo | Project Screenshot |
|---|---|
| [Open the Streamlit App](YOUR_STREAMLIT_APP_URL) *(replace with your deployed app URL)* | [View dashboard screenshot](kmeans_readme_assets/customer-segmentation-dashboard.webp) |

## 📸 Dashboard Preview

![Customer Segmentation Studio dashboard](kmeans_readme_assets/customer-segmentation-dashboard.webp)

## ✨ Features

- **Customer overview:** View the total customer count, number of clusters, model inertia, and silhouette score.
- **K-Means clustering:** Groups customers using annual income and spending score.
- **Cluster analysis:** Explore customer groups and compare their profiles.
- **Elbow method:** Inspect the inertia curve to help choose a suitable number of clusters.
- **Dataset explorer:** Preview the cleaned customer dataset and download the clustered data.
- **Customer prediction:** Enter a customer's annual income and spending score to estimate their cluster.
- **Theme support:** The dashboard and Plotly charts adapt to Streamlit's light or dark theme.
- **Default dataset:** Loads `customer_segments.csv` automatically; no upload step is required.

## 🧠 How It Works

1. The app loads the included `customer_segments.csv` dataset.
2. It cleans the relevant values and removes duplicate records.
3. `annual_income_lakh` and `spending_score` are selected as the clustering features.
4. `StandardScaler` scales the features before clustering.
5. K-Means assigns customers to clusters.
6. The dashboard visualizes the groups and reports clustering metrics, including inertia and silhouette score.

> Age, city, gender, and monthly visits are used for customer profiling. The K-Means model uses annual income and spending score as its clustering features.

## 🛠️ Tech Stack

- Python
- Streamlit
- Pandas and NumPy
- Scikit-learn (`KMeans`, `StandardScaler`, `silhouette_score`)
- Plotly

## 📂 Project Structure

```text
.
├── kmeans_streamlit_app.py          # Streamlit application
├── customer_segments.csv            # Default customer dataset
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
└── kmeans_readme_assets/
    └── customer-segmentation-dashboard.webp
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd YOUR_REPOSITORY_FOLDER
```

### 2. Create and activate a virtual environment (recommended)

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the Streamlit app

```bash
streamlit run kmeans_streamlit_app.py
```

The app will open in your browser. Keep `customer_segments.csv` in the same directory as `kmeans_streamlit_app.py` so the default dataset can be loaded.

## 📊 Dataset

The included dataset contains customer information such as:

- `customer_id`
- `gender`
- `age`
- `annual_income_lakh`
- `spending_score`
- `visits_per_month`
- `city`

The clustering model uses **annual income (₹ lakh)** and **spending score**. Other available fields support customer profiling in the dashboard.

## 📈 Evaluation

- **Inertia:** Measures the within-cluster sum of squared distances; lower values generally indicate more compact clusters.
- **Silhouette score:** Indicates how well-separated the clusters are. A higher score generally suggests clearer separation.

## ☁️ Deploy on Streamlit Community Cloud

1. Push the app, `customer_segments.csv`, and `requirements.txt` to your GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Create a new app and select your repository and branch.
4. Set the main file path to `kmeans_streamlit_app.py`.
5. Deploy the app.
6. Replace `YOUR_STREAMLIT_APP_URL` in this README with the deployed app URL.

## 👤 Author

**Your Name**

---

*Built as an unsupervised machine learning project using K-Means clustering.*
