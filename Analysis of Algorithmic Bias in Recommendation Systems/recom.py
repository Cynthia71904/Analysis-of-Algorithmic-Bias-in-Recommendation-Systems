import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
import math
import matplotlib.pyplot as plt
import os
import csv

with open('Reviews.csv', 'r', encoding='utf-8', errors='ignore') as file:
    df = pd.read_csv(file)
print(df.head())

df = df[["productID", "userID", "Score"]].rename(
    columns={"productID": "item", "userID": "user", "Score": "rating"}
)
df.dropna(inplace=True)

user_counts = df['user'].value_counts()
item_counts = df['item'].value_counts()
df = df[df['user'].isin(user_counts[user_counts >= 5].index)]
df = df[df['item'].isin(item_counts[item_counts >= 5].index)]

user2idx = {user: idx for idx, user in enumerate(df['user'].unique())}
item2idx = {item: idx for idx, item in enumerate(df['item'].unique())}
df['user_idx'] = df['user'].map(user2idx)
df['item_idx'] = df['item'].map(item2idx)

users = torch.tensor(df['user_idx'].values)
items = torch.tensor(df['item_idx'].values)
ratings = torch.tensor(df['rating'].values, dtype=torch.float32)

train_users, test_users, train_items, test_items, train_ratings, test_ratings = train_test_split(
    users, items, ratings, test_size=0.2, random_state=42
)
print(f"Train data: {len(train_users)} samples | Test data: {len(test_users)} samples")

class NCF(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=64):
        super(NCF, self).__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.fc1 = nn.Linear(embedding_dim * 2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, user, item):
        user_emb = self.user_embedding(user)
        item_emb = self.item_embedding(item)
        x = torch.cat([user_emb, item_emb], dim=-1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return self.sigmoid(x).squeeze()

model = NCF(num_users=len(user2idx), num_items=len(item2idx))
print(model)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(model, train_users, train_items, train_ratings, epochs=10, batch_size=256):
    model.train()
    num_samples = len(train_users)
    train_losses = []

    for epoch in range(epochs):
        epoch_loss = 0
        for i in range(0, num_samples, batch_size):
            batch_users = train_users[i:i + batch_size]
            batch_items = train_items[i:i + batch_size]
            batch_ratings = train_ratings[i:i + batch_size]

            optimizer.zero_grad()
            predictions = model(batch_users, batch_items)
            loss = criterion(predictions, batch_ratings)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / num_samples
        train_losses.append(avg_loss)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.10f}")
    return train_losses

def evaluate(model, test_users, test_items, test_ratings):
    model.eval()
    with torch.no_grad():
        predictions = model(test_users, test_items)
        mse = ((predictions - test_ratings) ** 2).mean().item()
        rmse = math.sqrt(mse)
    print(f"Test RMSE: {rmse:.10f}")
    return rmse


train_losses = train(model, train_users, train_items, train_ratings, epochs=10)
rmse = evaluate(model, test_users, test_items, test_ratings)

plt.figure(figsize=(8, 5))
plt.plot(range(1, len(train_losses) + 1), train_losses, marker='o', color='b')
plt.title(f"Training Loss Curve (Final RMSE = {rmse:.4f})")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.grid(True)
plt.tight_layout()
plt.savefig('results/ncf_loss_rmse.png', dpi=150)
plt.show()


torch.save(model.state_dict(), 'ncf_model.pth')
model.load_state_dict(torch.load('ncf_model.pth'))

def recommend_for_user(model, user, num_recommendations=10):
    item = torch.tensor(range(len(item2idx))).long()
    predictions = model(torch.tensor([user]).long().repeat(len(item)), item).detach().numpy()
    top_indices = predictions.argsort()[-num_recommendations:][::-1]
    recommended_items = [list(item2idx.keys())[i] for i in top_indices]
    return recommended_items

with open("user_recommendations.csv", 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["user_id", "recommended_items"])
    for user in user2idx.keys():
        user = user2idx[user]
        recommended_items = recommend_for_user(model, user)
        writer.writerow([user, ",".join(recommended_items)])

print("finished")