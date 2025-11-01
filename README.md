# 🎬 Movie Recommendation System using Restricted Boltzmann Machine (RBM)

This project implements a **Movie Recommendation System** using a **Restricted Boltzmann Machine (RBM)** built with **PyTorch**. The model is trained on the **MovieLens dataset** to predict user preferences and recommend movies based on historical rating patterns.

---

## 🧠 Project Overview

The RBM learns latent features from user–movie interactions and predicts unrated movies that a user is likely to enjoy. It uses a **stochastic, unsupervised learning approach** to reconstruct user rating vectors and generate personalized movie recommendations.

---

## ⚙️ Workflow

1. **Data Preparation**
   - Loaded and preprocessed MovieLens dataset (`movies.dat`, `users.dat`, `ratings.dat`).
   - Converted user–movie ratings into a matrix format (users as rows, movies as columns).
   - Transformed explicit ratings into binary preferences (liked vs. not liked).

2. **Model Architecture**
   - Implemented a **Restricted Boltzmann Machine** with:
     - Visible layer = number of movies  
     - Hidden layer = 100 latent features  
   - Used Gibbs Sampling for training and Contrastive Divergence to update weights.

3. **Training and Testing**
   - Trained the RBM for **10 epochs** on batches of 100 users.
   - Evaluated reconstruction loss to measure model performance.

4. **Prediction and Recommendation**
   - Predicted unseen movie ratings for each user.
   - Generated **Top-N movie recommendations** based on predicted probabilities.

---

## 🧰 Technologies Used

- **Python**
- **PyTorch**
- **NumPy**, **Pandas**
- **MovieLens Dataset (ml-100k, ml-1m)**

---

## ▶️ How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>

## Output :
Top 10 Recommended Movies for User 1:
1. The Matrix (Predicted rating probability: 0.9742)
2. Toy Story (Predicted rating probability: 0.9684)
3. Jurassic Park (Predicted rating probability: 0.9619)
...
