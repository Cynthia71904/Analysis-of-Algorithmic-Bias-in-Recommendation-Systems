import pandas as pd

df = pd.read_csv(r"C:\Users\Cynth\Amazon Sales Recommendation/user recommendations.csv")
print(df.head())

df_split = df['recommended_items'].str.split(',', expand=True)
df_split.columns = [f"rec_{i+1}" for i in range(df_split.shape[1])]
df_final = pd.concat([df[['user_id']], df_split], axis=1)
print(df_final.head())

df_final.to_csv(r"C:\Users\Cynth\Amazon Sales Recommendation\rec_new.csv", index=False)
