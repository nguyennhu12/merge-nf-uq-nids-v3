# BiLSTM 1-Stage Gaussian Fuzzy Residual Gate — NF-UQ-NIDS-v3

## 📋 Mô tả

Notebook này triển khai **1-Stage BiLSTM Classifier** với **Gaussian Fuzzy Residual Gate** cho bài toán phân loại tấn công mạng NF-UQ-NIDS-v3.

### Chuyển đổi từ 2-Stage → 1-Stage

| Thành phần | 2-Stage | 1-Stage |
|-----------|---------|----------|
| **Stage 1** | Binary (Benign vs Attack) | ❌ Bỏ qua |
| **Stage 2** | Multiclass (attack types) | ✅ Toàn bộ pipeline |
| **Architecture** | GaussianFuzzyResidualGate + BiLSTM×2 | ✅ Giữ nguyên |
| **Data Balance** | KMeans cap S1+S2 + SMOTE | ✅ Giữ nguyên |
| **BiLSTM n_in** | N_FEATURES_FULL | ✅ Giữ nguyên |
| **Evaluation** | Binary + Multiclass | ✅ Multiclass only |
| **Macro AUC Test** | ✅ Có | ✅ Có |

---

## 🏗️ Kiến trúc

### 1-Stage Flow
```
Input(B, N_FEATURES_FULL)
  ↓ GaussianFuzzyResidualGate
  → y = (1-g)*x + g*f(x)  [output cùng chiều input]
  ↓ Reshape → (B, seq_len, input_size)
  ↓ InputProjection → (B, seq_len, hidden)
  ↓ Multi-head Self-Attention (pre-LSTM)
  ↓ BiLSTM (bidirectional) → (B, seq_len, hidden×2)
  ↓ FuzzyAttentionPooling → (B, hidden×2)
  ↓ Attention-weighted fuzzy residual
  ↓ Head → (B, n_cls)  [Benign + attack classes]
```

### GaussianFuzzyResidualGate (v6)

**Parameters:**
- `center(n_features)`: khởi tạo = 0 — learnable
- `log_sigma(n_features)`: khởi tạo sao cho σ ≈ 1 — learnable
- `residual branch`: Linear(n,n) → ReLU → Linear(n,n)

**Forward:**
```python
sigma = softplus(log_sigma) + 1e-6
g = exp(-(x - center)² / (2·sigma²))
g = g / (max(g) + 1e-6)  # MaxNorm per-sample
f(x) = residual_branch(x)
y = (1-g)*x + g*f(x)  # fusion
```

**Output:** (B, n_features) — cùng chiều input, không tăng chiều

---

## 📊 Pipeline Dữ liệu

### Phase A: Scale Train Chunks (streaming)
- Đọc train chunks từ parquet
- Scale với quantile_scaler
- Lọc rare classes (< 5k train OR < 100 val)
- Lưu scaled chunks

### Phase B: Global MiniBatchKMeans
- Fit KMeans trên toàn bộ train data
- K = số attack classes keep
- Tính centroids → append K distance features
- N_FEATURES_FULL = N_FEATURES + K

### Phase C: Balanced 1-Stage Data
- Load attack + Benign với per-class cap (150k)
- SMOTE cho lớp tấn công < SMOTE_THRESHOLD (200k)
- Loại Infiltration khỏi SMOTE (đủ dữ liệu)
- Shuffle & return

### Load Val & Test
- Scale + append centroid-dist
- Lọc rare classes
- **KHÔNG SMOTE** — dữ liệu gốc để đánh giá trung thực

---

## ⚙️ Hyperparameters

| Tham số | Giá trị |
|--------|--------|
| `batch_size` | 8192 |
| `lr` | 1e-3 |
| `weight_decay` | 1e-4 |
| `epochs` | 50 |
| `patience` | 8 |
| `hidden_size` | 256 |
| `num_layers` | 2 |
| `dropout` | 0.25 |
| `ONE_STAGE_STEPS_CAP` | 650 |
| `SMOTE_THRESHOLD` | 200,000 |
| `SMOTE_K_NEIGHBORS` | 5 |
| `focal_label_smoothing` | 0.15 (multiclass) |
| `ONE_STAGE_CAP_PER_CLASS` | 150,000 |

---

## 📈 Metric

### Validation (Val Set, rare excluded, KHÔNG SMOTE)
- **Accuracy**: val_acc
- **Macro F1**: f1_1s
- **Macro AUC**: auc_1s['macro']
- **Best Epoch**: ep_1s
- **Training Time**: time_1s/60 (minutes)

### Test Set (rare excluded, KHÔNG SMOTE)
- **Overall Accuracy**: acc_mc
- **Macro F1**: f1_mc
- **Macro AUC**: auc_test_1s['macro']
- **Micro AUC**: auc_test_1s['micro']
- **Detection Latency (single-sample)**: lat_1s_single_ms (ms)
- **Throughput**: THROUGHPUT_1S (samples/sec)

---

## 📁 Output Files

```
/kaggle/working/outputs/
├── model_1stage_bilstm_gfrg.pt           # Model weights
├── model_1stage_bilstm_gfrg_cfg.pkl      # Model config
├── kmeans_global.pkl                     # KMeans model
├── centroids_global.npy                  # Centroid centers
├── kmeans_cfg.pkl                        # KMeans config
├── lc_1stage_bilstm_gfrg_multi.png       # Learning curves
├── auc_roc_1stage_bilstm_gfrg_test.png   # AUC-ROC curves
├── per_class_f1_bilstm.png               # Per-class F1
├── confusion_matrix_bilstm.png           # Confusion matrix
├── timing_metrics_bilstm.json            # Inference timing
└── full_report.csv                       # Classification report
```

---

## 🚀 Cách sử dụng

### 1. Chạy trên Kaggle

```bash
# Upload notebook lên Kaggle Notebook
# Chọn dataset: nguyennhuwz/nf-uq-nids-v3-shuffle-preprocessed
# Run cells theo thứ tự
```

### 2. Chạy locally

```python
# Cần cài đặt dependencies
pip install scikit-learn imbalanced-learn pyarrow pandas numpy torch matplotlib seaborn tqdm

# Đặt đường dẫn dataset
DATASET_DIR = '/path/to/nf-uq-nids-v3-shuffle-preprocessed'

# Run notebook cells
jupyter notebook bilstm-1stage-fuzzy-residualgate.ipynb
```

---

## 🔑 Key Features

✅ **1-Stage Multiclass** — Phân loại trực tiếp Benign + attack types
✅ **GaussianFuzzyResidualGate** — Gate-based feature transformation
✅ **Global KMeans** — Per-class balanced data  
✅ **SMOTE Minority** — Tăng mẫu lớp tấn công nhỏ (train only)
✅ **Rare-Class Filter** — Loại class < ngưỡng ra khỏi pipeline
✅ **Macro AUC Computation** — Đánh giá trên test set
✅ **Inference Timing** — Đo latency & throughput
✅ **Comprehensive Evaluation** — Reports + visualizations

---

## 📝 Notes

- **Rare-class filter**: Scan ngưỡng trước khi xử lý dữ liệu
- **SMOTE train-only**: Val/Test không bị SMOTE — đánh giá trung thực
- **Infiltration excluded**: Không SMOTE (đủ dữ liệu thực)
- **Weak-class boost**: Tăng weights cho class yếu (F1 thấp)
- **Per-class threshold tuning**: Điều chỉnh confidence per-class (nếu cần)

---

## 📚 References

- **Dataset**: NF-UQ-NIDS-v3 (Kaggle)
- **GaussianFuzzyResidualGate**: Copy từ mlp-gaussian-fuzzy-attention-v5
- **BiLSTM Architecture**: Pre-LSTM MHA + FuzzyAttentionPooling + residual
- **SMOTE**: imbalanced-learn library

---

## 👤 Author

**nguyennhu12** — GitHub

---

## 📄 License

MIT License — Feel free to use and modify for research purposes.
