import pandas as pd
import numpy as np
import math
from sklearn.preprocessing import StandardScaler
import mysql.connector

# ===== 1. Load Dataset =====
df = pd.read_csv("ecommerce_customer_data_large.csv")

# ===== 2. Cek & ubah kolom tanggal =====
df['Purchase Date'] = pd.to_datetime(df['Purchase Date'], errors='coerce')

# ===== 3. Agregasi per pelanggan =====
customer_df = df.groupby(['Customer ID', 'Customer Name', 'Customer Age', 'Gender']).agg({
    'Total Purchase Amount': 'sum',
    'Quantity': 'sum',
    'Purchase Date': 'nunique',
    'Returns': 'mean'
}).reset_index()

customer_df.rename(columns={
    'Total Purchase Amount': 'total_spending',
    'Quantity': 'total_quantity',
    'Purchase Date': 'shopping_frequency',
    'Returns': 'return_rate'
}, inplace=True)

# ===== 4. Normalisasi kolom numerik =====
scaler = StandardScaler()
numeric_cols = ['Customer Age', 'total_spending', 'total_quantity', 'shopping_frequency', 'return_rate']
customer_df[numeric_cols] = scaler.fit_transform(customer_df[numeric_cols])

# ===== 5. Bersihkan NaN menjadi None =====
customer_df = customer_df.where(pd.notnull(customer_df), None)

# ===== 6. Koneksi ke MySQL =====
try:
    conn = mysql.connector.connect(
        host="localhost",
        port=3306,
        user="root",
        password="rooter123",
        database="customer_segmentation"
    )
    cursor = conn.cursor()
    print("Koneksi ke MySQL sukses!")

    # ===== 7. Buat tabel kalau belum ada =====
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS customers (
        customer_id VARCHAR(50) PRIMARY KEY,
        age FLOAT,
        gender VARCHAR(20),
        total_spending FLOAT,
        total_quantity FLOAT,
        shopping_frequency FLOAT,
        return_rate FLOAT
    )
    """)

    def to_native(val):
        if val is None:
            return None
        if isinstance(val, float) and math.isnan(val):
            return None
        if pd.isna(val):
            return None
        return val

    # ===== 8. Insert data =====
    for _, row in customer_df.iterrows():
        params = (
            to_native(row['Customer ID']),
            to_native(row['Customer Age']),
            to_native(row['Gender']),
            to_native(row['total_spending']),
            to_native(row['total_quantity']),
            to_native(row['shopping_frequency']),
            to_native(row['return_rate'])
        )
        cursor.execute("""
        REPLACE INTO customers (customer_id, age, gender, total_spending, total_quantity, shopping_frequency, return_rate)
        VALUES (%s,%s,%s,%s,%s,%s,%s)
        """, params)

    conn.commit()
    print("Data berhasil dimasukkan ke MySQL!")

except mysql.connector.Error as e:
    print("Error:", e)

finally:
    if 'conn' in locals() and conn.is_connected():
        cursor.close()
        conn.close()

