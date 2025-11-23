import pandas as pd
import numpy as np
import kagglehub
import os
from pathlib import Path
from mlxtend.frequent_patterns import apriori, association_rules
import warnings
warnings.filterwarnings('ignore')

def download_dataset():
    # Download dataset dengan kagglehub
    print("\n" + "=" * 70)
    print("Mengunduh Dataset dari Kaggle...")
    print("=" * 70)
    
    try:
        path = kagglehub.dataset_download("mittalvasu95/the-bread-basket")
        print(f"Dataset berhasil diunduh ke: {path}")
        
        # Mencari file CSV dalam folder yang diunduh
        dataset_path = Path(path)
        csv_files = list(dataset_path.glob("*.csv"))
        
        if csv_files:
            csv_file = csv_files[0]
            print(f"File CSV ditemukan: {csv_file.name}")
            return str(csv_file)
        else:
            raise FileNotFoundError("File CSV tidak ditemukan dalam dataset")
            
    except Exception as e:
        print(f"Error saat mengunduh dataset: {e}")
        print("Mencoba menggunakan file lokal 'bread_basket.csv'...")
        
        # Fallback ke file lokal jika ada
        if os.path.exists('bread_basket.csv'):
            return 'bread_basket.csv'
        else:
            raise FileNotFoundError("Dataset tidak dapat diunduh dan file lokal tidak ditemukan")


def load_and_explore_data(csv_path):
    # Eksplorasi data awal
    print("\n" + "=" * 70)
    print("EXPLORASI DATA")
    print("=" * 70)
    
    # Load data
    df = pd.read_csv(csv_path)
    print(f"Dataset berhasil dimuat!")
    print(f"  Jumlah baris: {len(df):,}")
    print(f"  Jumlah kolom: {len(df.columns)}")
    
    # Informasi kolom
    print(f"\nKolom-kolom dalam dataset:")
    for col in df.columns:
        print(f"  - {col}: {df[col].dtype}")
    
    # Statistik dasar
    print(f"\nStatistik Dasar:")
    print(f"  Total transaksi: {df['Transaction'].nunique():,}")
    print(f"  Total item unik: {df['Item'].nunique():,}")
    print(f"  Total baris data: {len(df):,}")
    
    # Top 10 item terpopuler
    print(f"\nTop 10 Item Terpopuler:")
    top_items = df['Item'].value_counts().head(10)
    for idx, (item, count) in enumerate(top_items.items(), 1):
        print(f"  {idx:2d}. {item:25s} : {count:4d} kali")
    
    # Menampilkan contoh data
    print(f"\nContoh Data:")
    print(df.head().to_string(index=False))
    
    return df


def preprocess_data(df):
    # Cleaning dan transformasi ke format basket
    print("\n" + "=" * 70)
    print("DATA PREPROCESSING")
    print("=" * 70)
    
    # 1. Data Cleaning
    initial_rows = len(df)
    print(f"Jumlah baris awal: {initial_rows:,}")
    
    # Menghapus item "NONE" atau nilai kosong
    df = df[df['Item'].notna()]
    df = df[df['Item'] != 'NONE']
    df = df[df['Item'].str.strip() != '']
    
    print(f"Jumlah baris setelah cleaning: {len(df):,}")
    print(f"Baris yang dihapus: {initial_rows - len(df):,}")
    
    # 2. Transformasi ke format basket (One-Hot Encoding)
    print(f"\nMengubah data ke format basket (One-Hot Encoding)...")
    
    # Grouping berdasarkan Transaction dan Item
    basket = (df.groupby(['Transaction', 'Item'])['Item']
              .count()
              .unstack()
              .reset_index()
              .fillna(0)
              .set_index('Transaction'))
    
    # Konversi ke format binary (0 atau 1)
    # Menggunakan map() karena applymap() deprecated di pandas versi baru
    basket_sets = basket.map(lambda x: 1 if x >= 1 else 0)
    
    print(f"Transformasi selesai!")
    print(f"Dimensi dataset basket: {basket_sets.shape}")
    print(f"  - Jumlah transaksi: {basket_sets.shape[0]:,}")
    print(f"  - Jumlah item unik: {basket_sets.shape[1]:,}")
    
    return basket_sets


def apply_apriori(basket_sets, min_support=0.01):
    # Menerapkan algoritma Apriori untuk menemukan frequent itemsets
    print("\n" + "=" * 70)
    print("PENERAPAN ALGORITMA APRIORI")
    print("=" * 70)
    
    print(f"Parameter:")
    print(f"  Minimum Support: {min_support} ({min_support*100}%)")
    
    print(f"\nMenjalankan algoritma Apriori...")
    frequent_itemsets = apriori(basket_sets, min_support=min_support, use_colnames=True)
    
    print(f"Selesai!")
    print(f"  Jumlah frequent itemsets ditemukan: {len(frequent_itemsets):,}")
    
    # Statistik berdasarkan panjang itemset
    print(f"\nDistribusi berdasarkan panjang itemset:")
    frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(lambda x: len(x))
    length_dist = frequent_itemsets['length'].value_counts().sort_index()
    
    for length, count in length_dist.items():
        print(f"  {length}-itemsets: {count:4d} itemsets")
    
    return frequent_itemsets


def generate_association_rules(frequent_itemsets, metric="lift", min_threshold=1.0):
    # Menghasilkan association rules dari frequent itemsets
    print("\n" + "=" * 70)
    print("GENERATE ASSOCIATION RULES")
    print("=" * 70)
    
    print(f"Parameter:")
    print(f"  Metric: {metric}")
    print(f"  Minimum Threshold: {min_threshold}")
    
    print(f"\nMenghasilkan association rules...")
    rules = association_rules(frequent_itemsets, metric=metric, min_threshold=min_threshold)
    
    print(f"Selesai!")
    print(f"  Jumlah rules yang dihasilkan: {len(rules):,}")
    
    return rules


def analyze_and_display_results(rules, top_n=10):
    # Analisis hasil association rules
    print("\n" + "=" * 70)
    print("HASIL ANALISIS ASSOCIATION RULES")
    print("=" * 70)
    
    if len(rules) == 0:
        print("\nTidak ada rules yang ditemukan dengan parameter yang diberikan.")
        print("  Coba turunkan nilai min_support atau min_threshold.")
        return
    
    # Sorting berdasarkan confidence dan lift
    top_rules = rules.sort_values(['confidence', 'lift'], ascending=[False, False])
    
    # Statistik umum
    print(f"\nStatistik Rules:")
    print(f"  Support rata-rata    : {rules['support'].mean():.4f}")
    print(f"  Confidence rata-rata : {rules['confidence'].mean():.4f}")
    print(f"  Lift rata-rata       : {rules['lift'].mean():.4f}")
    print(f"  Lift maksimum        : {rules['lift'].max():.4f}")
    print(f"  Lift minimum         : {rules['lift'].min():.4f}")
    
    # Menampilkan top N rules
    print(f"TOP {top_n} ASSOCIATION RULES (berdasarkan Confidence & Lift)")
    print("=" * 70)
    
    for idx, row in top_rules.head(top_n).iterrows():
        antecedents = ', '.join(list(row['antecedents']))
        consequents = ', '.join(list(row['consequents']))
        
        print(f"Rule #{idx + 1}:")
        print(f"  Jika membeli: {antecedents}")
        print(f"  Maka juga membeli: {consequents}")
        print(f"  Support   : {row['support']:.4f} ({row['support']*100:.2f}%)")
        print(f"  Confidence: {row['confidence']:.4f} ({row['confidence']*100:.2f}%)")
        print(f"  Lift      : {row['lift']:.4f}")
        print(f"  Interpretasi: Pelanggan yang membeli '{antecedents}' memiliki")
        print(f"                kemungkinan {row['confidence']*100:.1f}% untuk juga membeli '{consequents}'\n")
    
    # Mencari rules dengan lift tertinggi
    print(f"TOP {min(5, len(top_rules))} RULES DENGAN LIFT TERTINGGI")
    print("=" * 70)
    
    top_lift_rules = rules.sort_values('lift', ascending=False).head(5)
    for idx, (_, row) in enumerate(top_lift_rules.iterrows(), 1):
        antecedents = ', '.join(list(row['antecedents']))
        consequents = ', '.join(list(row['consequents']))
        print(f"\n{idx}. [{antecedents}] → [{consequents}]")
        print(f"   Lift: {row['lift']:.2f}x (korelasi {row['lift']:.2f}x lebih kuat dari random)")
    
    return top_rules


def save_results(rules, output_file='association_rules_results.csv'):
    # Menyimpan hasil ke file CSV
    print("\n" + "=" * 70)
    print("MENYIMPAN HASIL")
    print("=" * 70)
    
    try:
        # Konversi frozenset ke string untuk CSV
        rules_export = rules.copy()
        rules_export['antecedents'] = rules_export['antecedents'].apply(lambda x: ', '.join(list(x)))
        rules_export['consequents'] = rules_export['consequents'].apply(lambda x: ', '.join(list(x)))
        
        # Simpan ke CSV
        rules_export.to_csv(output_file, index=False)
        print(f"Hasil berhasil disimpan ke: {output_file}")
        print(f"  Total rules yang disimpan: {len(rules_export):,}")
    except Exception as e:
        print(f"Error saat menyimpan file: {e}")


def main():
    print("\n" + "=" * 70)
    print(" " * 15 + "MARKET BASKET ANALYSIS")
    print(" " * 10 + "Menggunakan Algoritma Apriori")
    print("=" * 70)
    
    try:
        # 1. Download dan Load Dataset
        csv_path = download_dataset()
        df = load_and_explore_data(csv_path)
        
        # 2. Preprocessing
        basket_sets = preprocess_data(df)
        
        # 3. Apriori Algorithm
        # Parameter dapat disesuaikan:
        # - min_support: semakin rendah, semakin banyak itemsets yang ditemukan
        MIN_SUPPORT = 0.01  # 1%
        frequent_itemsets = apply_apriori(basket_sets, min_support=MIN_SUPPORT)
        
        # 4. Generate Association Rules
        # Parameter dapat disesuaikan:
        # - min_threshold: untuk lift, nilai >= 1 menunjukkan korelasi positif
        MIN_LIFT = 1.0
        rules = generate_association_rules(
            frequent_itemsets, 
            metric="lift", 
            min_threshold=MIN_LIFT
        )
        
        # 5. Analyze and Display Results
        TOP_N = 10
        top_rules = analyze_and_display_results(rules, top_n=TOP_N)
        
        # 6. Save Results
        save_results(rules)
        
        print("\n" + "=" * 70)
        print(" " * 20 + "ANALISIS SELESAI!")
        print("=" * 70)
        print("\nSemua proses telah selesai dengan sukses!")
        print("Hasil telah disimpan dalam file CSV.")
        
    except Exception as e:
        print(f"\nERROR: {e}")
        print("Program dihentikan karena terjadi kesalahan.")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()