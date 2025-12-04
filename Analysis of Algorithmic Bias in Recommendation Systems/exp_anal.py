import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
df = pd.read_csv("C:/Users/Cynth/Amazon Sales Recommendation/rec_new.csv")

all_recs = df[[f"rec_{i}" for i in range(1, 11)]].values.flatten()
item_counts = Counter(all_recs)
pop_df = pd.DataFrame(item_counts.items(), columns=['item_id', 'count']).sort_values('count', ascending=False)
plt.figure(figsize=(10, 5))
plt.bar(pop_df['item_id'][:20], pop_df['count'][:20])
plt.xticks(rotation=90)
plt.title('Top 20 Most Frequently Recommended Items')
plt.tight_layout()
plt.show()

item_popularity = pop_df.set_index('item_id')['count'].to_dict()
def avg_popularity(row):
    return sum(item_popularity.get(row[f"rec_{i}"], 0) for i in range(1, 11)) / 10
df['avg_popularity'] = df.apply(avg_popularity, axis=1)

print(df[['user_id', 'avg_popularity']].head())
plt.hist(df['avg_popularity'], bins=30)
plt.title("Distribution of Average Recommendation Popularity per User")
plt.show()

from itertools import combinations

def overlap_rate(list1, list2):
    return len(set(list1) & set(list2)) / len(set(list1) | set(list2))

users = df['user_id'].values
rec_lists = df[[f"rec_{i}" for i in range(1, 11)]].values.tolist()
import random
pairs = random.sample(list(combinations(range(len(users)), 2)), 50)
overlaps = [overlap_rate(rec_lists[i], rec_lists[j]) for i, j in pairs]

plt.hist(overlaps, bins=20)
plt.title("Distribution of Recommendation Overlap (Filter Bubble)")
plt.show()


