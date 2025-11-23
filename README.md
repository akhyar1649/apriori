# Market Basket Analysis - Algoritma Apriori

Proyek analisis keranjang belanja menggunakan algoritma Apriori untuk menemukan pola asosiasi pada dataset transaksi toko roti.

## Tentang Proyek

Project ini mengimplementasikan **Market Basket Analysis** menggunakan **Algoritma Apriori** untuk menemukan pola pembelian produk yang sering dibeli bersamaan. Dataset yang digunakan adalah **The Bread Basket** dari Kaggle, yang berisi data transaksi dari sebuah toko roti.

### Tujuan Analisis:

- Menemukan **frequent itemsets** (produk yang sering dibeli bersama)
- Menghasilkan **association rules** (aturan asosiasi antar produk)
- Memberikan insight untuk strategi:
  - Cross-selling
  - Product bundling
  - Store layout optimization
  - Inventory management

## Fitur Utama

1. **Auto-download Dataset**: Menggunakan `kagglehub` untuk otomatis download dataset dari Kaggle
2. **Explorasi Data Lengkap**: Statistik dan visualisasi data awal
3. **Data Preprocessing**: Cleaning dan transformasi otomatis
4. **Algoritma Apriori**: Implementasi dengan parameter yang dapat disesuaikan
5. **Association Rules**: Generasi dan analisis aturan asosiasi
6. **Output Terstruktur**: Hasil analisis yang mudah dibaca
7. **Export ke CSV**: Menyimpan hasil untuk analisis lebih lanjut
8. **Error Handling**: Penanganan error yang baik
9. **Kode Modular**: Fungsi-fungsi terpisah untuk kemudahan maintenance

## Prerequisites

- Python 3.8 atau lebih tinggi
- pip (Python package installer)
- Akun Kaggle (untuk download dataset)

## Instalasi

### 1. Clone atau Download Repository

```bash
cd /path/to/apriori
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Dependencies yang dibutuhkan:

- `pandas` - Data manipulation
- `numpy` - Numerical operations
- `mlxtend` - Machine learning extensions (Apriori algorithm)
- `kagglehub` - Kaggle dataset downloader

### 3. Setup Kaggle Authentication

Untuk menggunakan kagglehub, Anda perlu setup autentikasi Kaggle:

1. Login ke [Kaggle](https://www.kaggle.com)
2. Buka Settings → API → Create New Token
3. Download file `kaggle.json`
4. Letakkan di:
   - Linux/Mac: `~/.kaggle/kaggle.json`
   - Windows: `C:\Users\<username>\.kaggle\kaggle.json`

Atau jalankan command berikut:

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

## Cara Menggunakan

### Menjalankan Program

```bash
python apriori.py
```

Program akan:

1. Download dataset dari Kaggle (jika belum ada)
2. Melakukan explorasi data
3. Preprocessing data
4. Menjalankan algoritma Apriori
5. Menghasilkan association rules
6. Menampilkan hasil analisis
7. Menyimpan hasil ke file CSV

### Menyesuaikan Parameter

Edit file `apriori.py` pada fungsi `main()`:

```python
# Minimum support (1% = 0.01)
# Semakin rendah, semakin banyak itemsets yang ditemukan
MIN_SUPPORT = 0.01

# Minimum lift (1.0 = korelasi positif)
# Nilai >= 1 menunjukkan produk memiliki korelasi positif
MIN_LIFT = 1.0

# Jumlah top rules yang ditampilkan
TOP_N = 10
```

## Output

### 1. Console Output

Program akan menampilkan:

- Statistik dataset
- Item terpopuler
- Frequent itemsets yang ditemukan
- Top association rules
- Interpretasi hasil

### 2. File CSV

File `association_rules_results.csv` berisi:

- `antecedents`: Produk yang dibeli (IF)
- `consequents`: Produk yang direkomendasikan (THEN)
- `support`: Frekuensi kemunculan kombinasi
- `confidence`: Probabilitas membeli consequent jika membeli antecedent
- `lift`: Kekuatan korelasi antar produk
- Dan metrik lainnya

## Interpretasi Hasil

### Support

Mengukur seberapa sering itemset muncul dalam transaksi.

- Formula: `support(A) = (jumlah transaksi dengan A) / (total transaksi)`
- Contoh: Support 0.05 = muncul di 5% transaksi

### Confidence

Mengukur seberapa sering rule benar.

- Formula: `confidence(A → B) = support(A,B) / support(A)`
- Contoh: Confidence 0.80 = 80% pelanggan yang beli A juga beli B

### Lift

Mengukur kekuatan hubungan antar item.

- Formula: `lift(A → B) = confidence(A → B) / support(B)`
- `Lift = 1`: Tidak ada korelasi (independen)
- `Lift > 1`: Korelasi positif (dibeli bersamaan)
- `Lift < 1`: Korelasi negatif (jarang dibeli bersamaan)

## Contoh Output

```
Rule #1:
  Jika membeli: Coffee
  Maka juga membeli: Bread
  Support   : 0.0534 (5.34%)
  Confidence: 0.7821 (78.21%)
  Lift      : 2.4567
  Interpretasi: Pelanggan yang membeli 'Coffee' memiliki
                kemungkinan 78.2% untuk juga membeli 'Bread'
```

## Use Case Bisnis

Hasil analisis dapat digunakan untuk:

1. **Product Bundling**: Buat paket produk berdasarkan items yang sering dibeli bersama
2. **Cross-Selling**: Rekomendasi produk saat checkout
3. **Store Layout**: Tempatkan produk yang sering dibeli bersama berdekatan
4. **Inventory Planning**: Stok produk yang sering dibeli bersama secara proporsional
5. **Marketing Campaign**: Promosi kombinasi produk yang memiliki lift tinggi

## Dataset

**The Bread Basket Dataset**

- Sumber: [Kaggle](https://www.kaggle.com/datasets/mittalvasu95/the-bread-basket)
- Deskripsi: Data transaksi dari toko roti
- Fitur:
  - `Transaction`: ID transaksi
  - `Item`: Nama produk
  - `Date-Time`: Waktu transaksi
  - `Period`: Periode waktu (pagi/siang/malam)

## Troubleshooting

### Error: "No module named 'kagglehub'"

```bash
pip install kagglehub
```

### Error: "Dataset download failed"

- Pastikan file `kaggle.json` sudah di-setup dengan benar
- Cek koneksi internet
- Program akan mencoba menggunakan file lokal `bread_basket.csv` jika ada

### Error: "No rules generated"

- Turunkan nilai `MIN_SUPPORT` (misal dari 0.01 ke 0.005)
- Turunkan nilai `MIN_LIFT` (misal dari 1.0 ke 0.5)

### Memory Error

- Naikkan nilai `MIN_SUPPORT` untuk mengurangi itemsets
- Gunakan dataset yang lebih kecil

## Struktur Kode

```
apriori.py
├── download_dataset()          # Download dari Kaggle
├── load_and_explore_data()     # Load dan explorasi
├── preprocess_data()           # Cleaning dan transformasi
├── apply_apriori()             # Algoritma Apriori
├── generate_association_rules()# Generate rules
├── analyze_and_display_results()# Analisis hasil
├── save_results()              # Export ke CSV
└── main()                      # Fungsi utama
```

### Library yang Digunakan

- [mlxtend Documentation](http://rasbt.github.io/mlxtend/)
- [Pandas Documentation](https://pandas.pydata.org/)
- [KaggleHub Documentation](https://github.com/Kaggle/kagglehub)
