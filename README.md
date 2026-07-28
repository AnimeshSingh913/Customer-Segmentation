# Customer Segmentation using K-Means Clustering and PCA

## Project Objective
The objective of this project is to perform market basket / customer segmentation for a retail shopping mall. By analyzing demographic characteristics (**Age**, **Gender**) alongside behavioral metrics (**Annual Income**, **Spending Score**), we partition customers into distinct, actionable segments using **K-Means Clustering** and **Principal Component Analysis (PCA)** to empower tailored marketing strategies.

---

## Dataset Link
- **Dataset Name**: Mall Customer Segmentation Dataset
- **Kaggle Page**: [https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- **File**: `data/Mall_Customers.csv` (excluded from repository via `.gitignore` per assignment instructions).

---

## Libraries Used
- **Data Manipulation**: `pandas`, `numpy`
- **Machine Learning & Preprocessing**: `scikit-learn` (`StandardScaler`, `LabelEncoder`, `KMeans`, `PCA`, `silhouette_score`)
- **Data Visualization**: `matplotlib`, `seaborn`
- **Data Source Download Tool**: `kaggle`

---

## Methodology

### Task 1 — Data Understanding
1. **Data Loading**: Loaded dataset containing 200 records and 5 features (`CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`).
2. **Feature Classification**:
   - **Numerical Features**: `Age` (18–70 yrs), `Annual Income (k$)` ($15k–$137k), `Spending Score (1-100)` (1–99).
   - **Categorical Features**: `Gender` (`Male`, `Female`).

### Task 2 — Data Preprocessing
1. **Missing Values**: Checked missing values (`df.isnull().sum()`); verified dataset is 100% complete with zero null values.
2. **Identifier Removal**: Dropped `CustomerID` column as it carries no predictive or segmentational signals.
3. **Gender Encoding**: Encoded categorical binary feature `Gender` via `LabelEncoder` (`Female` -> `0`, `Male` -> `1`).
4. **Feature Standardization**: Scaled all **4 numerical features** (`Age`, `Annual Income`, `Spending Score`, `Gender_Encoded`) using `StandardScaler` ($\mu=0, \sigma=1$) to establish a 4D feature matrix where scale disparities do not distort Euclidean distance calculations in K-Means.

### Task 3 — Model Development
1. **Elbow Method**: Calculated Within-Cluster Sum of Squares (WCSS / Inertia) across $K \in [1, 10]$ on the full 4D scaled feature matrix.
2. **Optimal K Determination**: Selected optimal cluster count $K = 5$ by analyzing the inflection point of the elbow curve and geometric distance to the secant line.
3. **K-Means Clustering**: Trained `KMeans(n_clusters=5, random_state=42, n_init=10)` on all 4 scaled features and assigned resulting cluster labels to the dataset.
4. **PCA Dimensionality Reduction**: Fitted `PCA(n_components=2)` on the **SAME** 4D scaled feature matrix to project high-dimensional clusters onto 2 principal components for visual interpretation.

---

## Results

### Quantitative Metrics
- **Chosen Cluster Count ($K$)**: **5**
- **Silhouette Score**: **0.3041**
- **PCA Variance Explained**:
  - **PC1 Variance**: **33.69%**
  - **PC2 Variance**: **26.23%**
  - **Total Cumulative Variance**: **59.92%**

---

### Visualizations

#### 1. Elbow Method Curve (`elbow_curve.png`)
![Elbow Curve](elbow_curve.png)
*Figure 1: WCSS vs. Number of Clusters (K), demonstrating the clear inflection point at K=5.*

#### 2. Customer Segments Scatter Plot (`cluster_scatter.png`)
![Cluster Scatter](cluster_scatter.png)
*Figure 2: Customer distribution mapped across Annual Income vs Spending Score, colored by cluster label.*

#### 3. PCA 2D Projection (`pca_visualization.png`)
![PCA Visualization](pca_visualization.png)
*Figure 3: 2D scatter plot of Principal Components (PC1 vs PC2) with 59.9% total variance explained caption.*

---

### Empirical Cluster Profiles

| Cluster Label | Segment Name | Avg Age | Avg Annual Income (k$) | Avg Spending Score (1-100) | Customer Count | Key Characteristics |
|:---:|:---|:---:|:---:|:---:|:---:|:---|
| **0** | **Target High Earners** | 32.7 yrs | $86.54k | 82.13 | 39 | Young/middle-aged high earners with high spending propensity. Primary revenue driver. |
| **1** | **Frugal High Earners** | 36.5 yrs | $89.52k | 18.00 | 29 | High earners who spend conservatively. High potential for targeted premium engagement. |
| **2** | **Mature Moderate Shoppers** | 49.8 yrs | $49.23k | 40.07 | 43 | Older demographic with moderate income and steady, conservative spending. |
| **3** | **Young Spenders** | 24.9 yrs | $39.72k | 61.20 | 54 | Young demographic with lower income but high spending score. Highly impulse-driven. |
| **4** | **Older Low Spenders** | 55.7 yrs | $53.69k | 36.77 | 35 | Senior demographic with low spending scores. Price-sensitive budget shoppers. |

---

## Conclusion

### Executive Summary
This project successfully implemented an end-to-end unsupervised learning pipeline for shopping mall customer segmentation using K-Means ($K=5$) and PCA on the 4D standardized feature set (`Age`, `Annual Income`, `Spending Score`, `Gender_Encoded`). PCA successfully preserved **59.92%** of overall feature variance while projecting data into a clear 2D space.

### Business Applications
1. **VIP Loyalty & Luxury Campaigns**: Focus high-tier loyalty rewards and premium invitations on **Cluster 0** (High Income, High Spending) to maximize customer lifetime value (LTV). Deploy value-focused premium campaigns for **Cluster 1** (High Income, Low Spending) to convert saving behavior into active purchasing.
2. **Targeted Promotions & Social Marketing**: Target **Cluster 3** (Young High Spenders) with trendy, short-term flash sales via social media. Target **Clusters 2 & 4** with practical coupons and essential goods discounts.

### Model Limitations & Technique Strengths
- **K-Means Limitation**: Requires pre-specifying cluster count $K$, assumes hyper-spherical clusters of similar variance, and is sensitive to random initialization and outliers.
- **PCA Advantage**: Reduces feature space dimensionality while preserving maximum linear variance, mitigating multicollinearity/noise, and enabling 2D visual analysis of multi-dimensional cluster boundaries.
