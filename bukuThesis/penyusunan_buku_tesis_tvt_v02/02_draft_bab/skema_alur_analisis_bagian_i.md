# Skema Alur Analisis Bagian I

Bagian I diposisikan sebagai bab pembahasan dan analisis hasil eksperimen. Alurnya tidak hanya melaporkan bahwa model sudah dijalankan, tetapi membangun rantai bukti dari protokol eksperimen, hasil per kerangka waktu, analisis lintas-kerangka waktu, hingga kesimpulan penelitian.

## Diagram Visual

![Diagram alur analisis Bagian I](diagram_alur_analisis_bagian_i.png)

Versi vektor: [diagram_alur_analisis_bagian_i.svg](diagram_alur_analisis_bagian_i.svg)

## Alur Utama

```mermaid
flowchart TD
    A[Ruang lingkup eksperimen] --> B[Implementasi model]
    B --> C[Protokol evaluasi dan metrik]
    C --> D[Analisis H4]
    C --> E[Analisis D1]
    D --> F[Kesimpulan H4: FLF-LSTM sebagai model utama]
    E --> G[Kesimpulan D1: FLF-BiLSTM sebagai model utama]
    F --> H[Analisis arsitektur FLF]
    G --> H
    H --> I[Sintesis lintas-kerangka waktu]
    I --> J[Pembahasan hasil]
    J --> K[Kesimpulan Bagian I]
```

## Fungsi Tiap Tahap Analisis

| Tahap | Fungsi Analisis | Pertanyaan yang Dijawab |
| --- | --- | --- |
| Ruang lingkup eksperimen | Menetapkan model, data, dan batas pembahasan | Eksperimen apa yang benar-benar dianalisis? |
| Implementasi model | Menjelaskan pipeline ARIMA, FLF-LSTM, dan FLF-BiLSTM | Bagaimana setiap model menghasilkan prediksi OHLC? |
| Protokol evaluasi | Menetapkan metrik utama dan analisis pendukung | Dengan ukuran apa model dibandingkan? |
| Analisis H4 | Membaca hasil pada kerangka waktu intraday | Model mana yang paling kuat pada H4, dan mengapa? |
| Analisis D1 | Membaca hasil pada kerangka waktu harian | Model mana yang paling kuat pada D1, dan mengapa? |
| Analisis arsitektur | Membandingkan perilaku FLF-LSTM dan FLF-BiLSTM | Apakah satu arsitektur selalu lebih unggul? |
| Sintesis lintas-kerangka waktu | Membandingkan H4 dan D1 secara proporsional | Apakah pola hasil konsisten ketika resolusi waktu berubah? |
| Pembahasan hasil | Menafsirkan angka, visual, outlier, dan batas model | Apa makna ilmiah dari hasil eksperimen? |
| Kesimpulan Bagian I | Merangkum jawaban utama eksperimen | Apa temuan final yang dapat dipertanggungjawabkan? |

## Pola Pembacaan Tiap Kerangka Waktu

Analisis H4 dan D1 sebaiknya menggunakan urutan yang sama agar pembaca melihat perbandingan yang adil.

1. Ringkasan hasil agregat: menentukan model terbaik berdasarkan MAE / MAE (pips), R² / R² AVG HLC, dan Directional Accuracy.
2. Perbandingan per komponen OHLC: melihat komponen mana yang paling kuat atau lemah untuk tiap model.
3. Perbandingan per fold: menilai konsistensi kemenangan model.
4. Kurva loss dan val_loss: membaca konvergensi dan indikasi stabilitas pelatihan model FLF.
5. Visual aktual vs prediksi OHLC: memeriksa apakah prediksi mengikuti level, range, dan pola candle.
6. MAE terhadap ATR: membaca error relatif terhadap volatilitas.
7. Outlier dan shock candle: menjelaskan kapan model mengalami underreaction.
8. Candle coherence ARIMA: menunjukkan keterbatasan baseline statistik yang memprediksi OHLC secara terpisah.
9. Diagnostik residual ARIMA: membaca bias, sebaran residual, autokorelasi, dan hasil Ljung-Box.
10. Kesimpulan kerangka waktu: menetapkan model utama untuk H4 atau D1.

## Simpulan Analisis H4

H4 diarahkan pada simpulan bahwa FLF-LSTM menjadi model utama. Dasarnya adalah MAE / MAE (pips) paling rendah, R² / R² AVG HLC paling kuat, kemenangan fold yang konsisten, dan dukungan visual aktual-prediksi. FLF-BiLSTM tetap penting sebagai pembanding arsitektural, terutama karena Directional Accuracy lebih tinggi, tetapi keunggulan arah tidak cukup untuk menggeser FLF-LSTM sebagai model utama H4.

## Simpulan Analisis D1

D1 diarahkan pada simpulan bahwa FLF-BiLSTM menjadi model utama. Dasarnya adalah error agregat paling rendah, R² / R² AVG HLC paling kuat, dan performa yang lebih merata pada komponen OHLC. FLF-LSTM tetap kompetitif, tetapi tidak menjadi pemenang utama pada kerangka waktu harian. ARIMA tetap berfungsi sebagai baseline, tetapi tertinggal pada akurasi agregat dan memiliki keterbatasan candle coherence.

## Sintesis Lintas-Kerangka Waktu

Analisis lintas-kerangka waktu tidak diarahkan untuk mencari satu arsitektur tunggal yang selalu menang. Sintesis utamanya adalah bahwa keluarga model FLF berbasis deep learning lebih kuat daripada ARIMA pada kedua kerangka waktu, tetapi arsitektur terbaik bergantung pada karakter temporal data. H4 lebih sesuai dengan FLF-LSTM, sedangkan D1 lebih sesuai dengan FLF-BiLSTM.

Perbandingan H4 dan D1 juga tidak boleh hanya memakai MAE absolut. D1 memiliki rentang candle dan volatilitas lebih besar, sehingga pembacaan perlu dibantu oleh MAE/ATR, R², konsistensi fold, dan visual OHLC aktual-prediksi.

## Kesimpulan Bagian I

Kesimpulan Bagian I sebaiknya memuat lima pernyataan utama.

1. Eksperimen berhasil mengimplementasikan dan membandingkan ARIMA, FLF-LSTM, dan FLF-BiLSTM untuk prediksi OHLC satu langkah ke depan.
2. Model FLF berbasis deep learning mengungguli baseline ARIMA pada akurasi agregat di H4 dan D1.
3. Model utama H4 adalah FLF-LSTM, sedangkan model utama D1 adalah FLF-BiLSTM.
4. Tidak ada satu arsitektur yang dominan untuk semua kerangka waktu; pemilihan model harus mempertimbangkan karakter temporal data.
5. Hasil eksperimen lebih tepat ditafsirkan sebagai estimasi level dan range harga OHLC berdasarkan evaluasi kronologis.

## Catatan Batas Interpretasi

Temuan outlier dan shock candle perlu dipertahankan dalam pembahasan karena menunjukkan batas model. Model FLF cenderung underreaction ketika candle aktual mengalami ekspansi range yang tajam. Sementara itu, ARIMA tetap berguna sebagai baseline statistik, tetapi memiliki keterbatasan struktural karena prediksi Open, High, Low, dan Close dilakukan secara terpisah sehingga candle coherence tidak selalu terjaga.
