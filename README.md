# 🧩 Customer Segmentation using K-Means & PSO

A machine learning project that explores **customer segmentation using clustering techniques**, comparing traditional **K-Means clustering** with **Particle Swarm Optimization (PSO)** for identifying meaningful customer groups.

The project uses customer demographic and spending data to discover naturally occurring customer segments without requiring predefined labels.

---

## ✨ Key Features

- 📊 Customer segmentation using unsupervised learning
- ⚡ K-Means clustering implementation
- 🐝 Particle Swarm Optimization (PSO) for cluster optimization
- 📏 Feature standardization using `StandardScaler`
- 📐 Silhouette Score for cluster evaluation
- 🔍 Automatic exploration of different cluster counts
- 📈 Cluster visualization
- ⚖️ Comparison between K-Means and PSO

---

## 🧠 Machine Learning Approach

The project uses two different approaches to solve the clustering problem.

### 1. K-Means Clustering

K-Means divides the dataset into a predefined number of clusters by iteratively:

1. Selecting initial centroids
2. Assigning data points to their nearest centroid
3. Recalculating centroid positions
4. Repeating until the clusters stabilize

### 2. Particle Swarm Optimization

PSO treats possible clustering solutions as **particles in a search space**.

Each particle represents a possible set of cluster centroids. Particles update their positions based on their own best solution and the best solution found by the swarm.

The objective is to search for centroid configurations that produce better clustering quality.

---

## 🔄 Project Workflow

```text
              Customer Dataset
                     │
                     ▼
              Data Preprocessing
                     │
                     ▼
              Feature Selection
                     │
                     ▼
              Feature Scaling
                     │
             ┌───────┴────────┐
             ▼                ▼
          K-Means             PSO
             │                │
             ▼                ▼
        Cluster Labels    Optimized
                          Centroids
             │                │
             └───────┬────────┘
                     ▼
             Silhouette Score
                     │
                     ▼
              Model Comparison
                     │
                     ▼
             Cluster Visualization
````

---

## 📊 Dataset

The project uses the **Mall Customers dataset**, containing customer information such as:

| Feature        | Description                |
| -------------- | -------------------------- |
| CustomerID     | Unique customer identifier |
| Gender         | Customer gender            |
| Age            | Customer age               |
| Annual Income  | Annual income in thousands |
| Spending Score | Spending score from 1–100  |

The data is processed before clustering so that features with different numerical scales do not disproportionately influence the results.

---

## ⚙️ Preprocessing

The preprocessing stage includes:

* Loading the dataset using Pandas
* Selecting relevant clustering features
* Removing features that are not useful for clustering
* Converting categorical information where required
* Standardizing numerical features using `StandardScaler`

Feature scaling is particularly important because clustering algorithms rely on distances between data points.

---

## 📐 Evaluation

The clustering results are evaluated using the **Silhouette Score**.

The Silhouette Score measures how well each data point fits within its assigned cluster compared with neighboring clusters.

A higher score generally indicates:

* Better-defined clusters
* Greater separation between clusters
* Better similarity between points within the same cluster

The score is used to compare different cluster configurations and evaluate the quality of the resulting segmentation.

---

## ⚖️ K-Means vs PSO

| Aspect         | K-Means                          | PSO                                           |
| -------------- | -------------------------------- | --------------------------------------------- |
| Type           | Clustering algorithm             | Optimization algorithm                        |
| Approach       | Iterative centroid refinement    | Population-based search                       |
| Initialization | Initial centroids                | Swarm of particles                            |
| Optimization   | Local centroid updates           | Global search behavior                        |
| Main Goal      | Minimize within-cluster distance | Search for an optimal clustering solution     |
| Complexity     | Generally simpler                | More computationally intensive                |
| Parameters     | Number of clusters               | Particles, iterations, coefficients, clusters |

### Why use PSO?

K-Means can be affected by its initial centroid positions and may converge to a local optimum.

PSO provides a different optimization strategy by searching through multiple candidate solutions simultaneously.

This makes the comparison useful for studying whether a population-based optimization approach can find better clustering configurations.

---

## 📁 Project Structure

```text
Customer-Segmentation-using-PSO/
│
├── main.py
├── data.py
├── clustering.py
├── pso.py
├── objective.py
├── evaluation.py
│
├── Mall_Customers.csv
├── requirements.txt
└── README.md
```

### Main Components

* `main.py` — Runs the overall clustering workflow
* `data.py` — Loads and preprocesses the dataset
* `clustering.py` — K-Means clustering implementation
* `pso.py` — Particle Swarm Optimization implementation
* `objective.py` — Defines the optimization objective
* `evaluation.py` — Evaluates clustering quality
* `Mall_Customers.csv` — Customer dataset

---

## 🛠️ Tech Stack

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Matplotlib**

### Machine Learning Techniques

* K-Means Clustering
* Particle Swarm Optimization
* Feature Scaling
* Silhouette Analysis
* Unsupervised Learning

---

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Customer-Segmentation-using-PSO
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the project

```bash
python main.py
```

---

## 📈 Results

The project evaluates clustering solutions using the **Silhouette Score** and visualizes the resulting customer segments.

The comparison between K-Means and PSO provides insight into how a traditional clustering algorithm performs against a population-based optimization approach.

The exact results may vary depending on parameters such as:

* Number of clusters
* Number of PSO particles
* Number of iterations
* PSO coefficients
* Random initialization

---

## 🎯 Project Objective

The main objective is to apply **unsupervised machine learning and optimization techniques** to a real-world customer segmentation problem.

The project demonstrates how customer data can be transformed into meaningful groups that could potentially support:

* Targeted marketing
* Customer profiling
* Personalized offers
* Business strategy
* Customer behavior analysis

---

## 🔮 Future Scope

Possible improvements include:

* 🤖 Hybrid K-Means + PSO clustering
* 📊 Interactive clustering dashboards
* 🧠 Automatic determination of the optimal number of clusters
* 📈 Comparison with DBSCAN and hierarchical clustering
* ⚡ PSO parameter optimization
* 📉 Dimensionality reduction using PCA
* 🏷️ Automatic customer segment labeling
* 🌐 Deployment as an interactive web application

---

## 📌 Project Status

✅ **Completed — Academic Machine Learning Project**

The project demonstrates and compares two different approaches to customer segmentation: **K-Means clustering and Particle Swarm Optimization**.

---

## 👨‍💻 Author

**Gagandeep Singh**

B.Tech CSE — AI & Machine Learning

---

⭐ If you found this project interesting, consider giving the repository a star!
