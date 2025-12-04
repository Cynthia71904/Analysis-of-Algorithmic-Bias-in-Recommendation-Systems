# Overview

This project studies algorithmic bias in AI recommendation systems using a Neural Collaborative Filtering (NCF) model on an Amazon review dataset. It quantifies popularity bias, where a few items dominate recommendations, and filter bubbles, where personalization isolates users. The results highlight the tension between accuracy and ecosystem diversity, emphasizing fairness and long-term platform health.

# Methods

NCF Model: Combines matrix factorization with MLP to capture non-linear user-item interactions.

Data: Filtered users/items with fewer than five interactions; IDs mapped to integers.

Training: Predicts ratings with embeddings + fully connected layers, optimized via MSE and Adam. 80/20 train-test split.

Analysis: Popularity measured by recommendation frequency; filter bubbles measured by Jaccard similarity across users.

# Key Findings

Popularity Bias: Top 10% of items received 78% of recommendations.

Filter Bubbles: Most user pairs had near-zero recommendation overlap.

Personalized recommendations boost engagement but can limit discovery and diversity.

# Usage

Place Reviews.csv in the project folder.

Run preprocessing: python prepro.py

Train NCF and generate recommendations: python recom.py

Analyze bias and filter bubbles: python exp_anal.py

Visualizations include top recommended items, popularity distribution, and user overlap.

# License

MIT
