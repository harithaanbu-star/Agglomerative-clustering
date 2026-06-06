# 🛍️ Mall Customer Segmentation using Hierarchical (Agglomerative) Clustering

![Python](https://img.shields.io/badge/Python-3.x-blue?style=flat&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=flat&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat&logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=flat)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-4C72B0?style=flat)
![SciPy](https://img.shields.io/badge/SciPy-Scientific-8CAAE6?style=flat&logo=scipy)

An unsupervised machine learning project that segments mall customers into groups using **Agglomerative Hierarchical Clustering**. A **Dendrogram** is used to visually determine the optimal number of clusters, and the result is evaluated using the **Silhouette Score**.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Dendrogram Analysis](#-dendrogram-analysis)
- [Model Results](#-model-results)
- [Evaluation](#-evaluation)
- [Technologies Used](#-technologies-used)
- [How to Run](#-how-to-run)
- [Key Takeaways](#-key-takeaways)

---

## 🔍 Overview

**Agglomerative Hierarchical Clustering** is a bottom-up clustering approach — it starts by treating each data point as its own cluster and progressively merges the closest pairs until the desired number of clusters is reached. Unlike K-Means, this method does not require specifying k upfront; instead, a **Dendrogram** guides the decision. This project applies it to mall customer data to find meaningful customer segments.

---

## 📊 Dataset

**File:** `Mall_Customers.csv`

| Column | Description |
|--------|-------------|
| `CustomerID` | Unique customer identifier |
| `Genre` | Gender of the customer |
| `Age` | Age of the customer |
| `Annual_Income_(k$)` | Annual income in thousands of dollars |
| `Spending_Score` | Score assigned by the mall (1–100) based on spending behavior |

**Dataset Stats:**
- 200 records, 5 features
- No missing values (confirmed via `isnull().sum()` and `missingno` bar chart)
- Age range: 18 – 70
- Annual Income range: $15k – $137k
- Spending Score range: 1 – 99

---

## 🔄 Project Workflow

```
Data Loading → EDA → Missing Value Check → Encoding → Feature Selection → Train-Test Split → Dendrogram → Agglomerative Clustering → Silhouette Evaluation
```

1. **Data Loading** — Loaded `Mall_Customers.csv` using Pandas
2. **EDA** — `df.info()`, `df.describe()`, boxplots for `Genre`, `Age`, `Annual_Income_(k$)`
3. **Missing Value Check** — `isnull().sum()` + `missingno` bar chart (no nulls found)
4. **Encoding** — `Genre` encoded (Male=1, Female=0) using `LabelEncoder`
5. **Feature Selection** — Features: `Genre`, `Age`, `Annual_Income_(k$)`; Target: `Spending_Score`
6. **Train-Test Split** — 80/20 split with `random_state=42`
7. **Dendrogram** — Plotted using `scipy.cluster.hierarchy.linkage` with Ward method
8. **Agglomerative Clustering** — Fit on training data with `n_clusters=4`
9. **Evaluation** — Silhouette Score computed on training labels

---

## 🌳 Dendrogram Analysis

```python
linked = linkage(xtrain, method='ward')
dendrogram(linked)
```

- **Method used:** Ward linkage — minimizes within-cluster variance at each merge step
- **Plot:** X-axis = observations, Y-axis = distance (dissimilarity)
- **How to read:** The number of clusters is chosen by cutting the dendrogram at the level where the longest vertical lines appear without being crossed by a horizontal line
- **Result:** The dendrogram suggested **4 clusters** as the optimal split

---

## 📐 Model Configuration

```python
hc = AgglomerativeClustering(n_clusters=4, metric='euclidean', linkage='ward')
train_labels = hc.fit_predict(xtrain)
```

| Parameter | Value |
|-----------|-------|
| `n_clusters` | 4 |
| `metric` | euclidean |
| `linkage` | ward |
| Train size | 160 samples (80%) |
| Test size | 40 samples (20%) |

**Cluster Labels Output (Training Set):**
```
[0 2 1 1 0 2 3 3 0 1 0 0 3 0 0 1 0 0 0 0 ...]
```
Labels range from 0 to 3 — 4 distinct customer segments found.

---

## 📊 Evaluation

```python
score = silhouette_score(xtrain, train_labels)
# Silhouette Score = 0.413
```

| Metric | Value |
|--------|-------|
| Silhouette Score | **0.413** |
| Interpretation | Moderate — clusters are reasonably well separated |

**Silhouette Score Guide:**

| Score Range | Interpretation |
|-------------|----------------|
| 0.71 – 1.00 | Strong structure |
| 0.51 – 0.70 | Reasonable structure |
| **0.26 – 0.50** | **Weak but present structure** ← This model |
| < 0.25 | No substantial structure |

> A score of **0.413** indicates moderate cluster separation. The features used (Genre, Age, Annual Income) may not be the strongest separators — using `Annual_Income` and `Spending_Score` (as in K-Means) might yield a higher score.

---

## 🛠️ Technologies Used

- **Python 3.x**
- **Pandas** — Data loading and manipulation
- **NumPy** — Numerical operations
- **Matplotlib** — Dendrogram and boxplot visualization
- **Seaborn** — Boxplots for EDA
- **missingno** — Missing value visualization
- **Scikit-learn** — `AgglomerativeClustering`, `LabelEncoder`, `train_test_split`, `silhouette_score`
- **SciPy** — `linkage`, `dendrogram` for hierarchical structure

---

## ▶️ How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/mall-customer-hierarchical.git
   cd mall-customer-hierarchical
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn scipy missingno
   ```

3. **Place the dataset**

   Ensure `Mall_Customers.csv` is in the project root directory.

4. **Run the notebook**
   ```bash
   jupyter notebook Mall_Customer_Hierarchical.ipynb
   ```

---

## 📁 Project Structure

```
mall-customer-hierarchical/
│
├── Mall_Customers.csv                   # Dataset
├── Mall_Customer_Hierarchical.ipynb    # Jupyter Notebook
└── README.md                            # Project documentation
```

---

## 💡 Key Takeaways

- Agglomerative clustering is a **bottom-up** approach — no need to specify k before seeing the data
- The **Dendrogram** with Ward linkage visually guided the choice of **4 clusters**
- **Silhouette Score of 0.413** indicates moderate cluster quality with the chosen features
- Features used: `Genre`, `Age`, `Annual_Income_(k$)` — `Spending_Score` was kept as the target/label
- `missingno` confirmed a completely clean dataset with zero missing values
- Ward linkage minimizes within-cluster variance, making it the most commonly recommended linkage method

