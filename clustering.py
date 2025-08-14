import mysql.connector
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import numpy as np

# ===== 1. Koneksi ke MySQL =====
conn = mysql.connector.connect(
    host='localhost',
    port=3306,
    user='root',
    password='rooter123',
    database='customer_segmentation'
)
cursor = conn.cursor()

# ===== 2. Ambil data dari MySQL =====
query = """
SELECT customer_id, age, gender, total_spending, total_quantity, shopping_frequency, return_rate
FROM customers
"""
df = pd.read_sql(query, conn)

# ===== 3. Bersihkan NaN dengan 0 =====
features = ['total_spending', 'total_quantity', 'shopping_frequency', 'return_rate']
X = df[features].fillna(0)

# ===== 4. Elbow Method =====
inertia = []
K_range = range(1, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X)
    inertia.append(km.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(K_range, inertia, marker='o')
plt.xlabel('Jumlah Cluster (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method untuk Menentukan k')
plt.show()

# ===== 5. Cari k optimal otomatis =====
diffs = np.diff(inertia)
diff_ratios = diffs[1:] / diffs[:-1]
optimal_k = np.argmin(diff_ratios) + 2

print(f"Jumlah cluster optimal yang dipilih otomatis: {optimal_k}")

# ===== 6. Jalankan K-Means =====
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
df['cluster'] = kmeans.fit_predict(X)

# ===== 7. Simpan ke MySQL =====
cursor.execute("ALTER TABLE customers ADD COLUMN IF NOT EXISTS cluster INT")
for i, row in df.iterrows():
    cursor.execute("""
        UPDATE customers
        SET cluster = %s
        WHERE customer_id = %s
    """, (int(row['cluster']), row['customer_id']))

conn.commit()

# ===== 8. Visualisasi hasil cluster =====
plt.figure(figsize=(7, 5))
scatter = plt.scatter(df['total_spending'], df['total_quantity'], c=df['cluster'], cmap='viridis', s=50)
plt.xlabel('Total Spending')
plt.ylabel('Total Quantity')
plt.title('Visualisasi Customer Clusters')
plt.colorbar(scatter, label='Cluster')
plt.show()

df.to_csv("hasil_clustering.csv", index=False)

cursor.close()
conn.close()

print("Clustering selesai, hasil disimpan di MySQL, dan visualisasi dibuat.")
