# Toxic Comment Detection (Multi-label) — DeBERTa v3 Large

Phân loại **bình luận độc hại** theo dạng **multi-label classification** với 6 nhãn:  
`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`.

> Model chính: **microsoft/deberta-v3-large** (fine-tuning)  
> Dataset: **Jigsaw Toxic Comment Classification (Kaggle)**

---

## 🎯 Mục tiêu

Xây dựng mô hình NLP nhận diện bình luận độc hại, tối ưu hiệu năng trên dữ liệu **mất cân bằng mạnh** (nhãn hiếm như `threat`, `identity_hate`, `severe_toxic`).

---

## 🖥️ Training Environment

- **GPU**: **32GB VRAM**
- **CUDA**: **129**

---

## 🧠 Phương pháp

- **Tokenizer**: DeBERTa tokenizer
- **Input length**: `MAX_LEN = 256` (padding/truncation)
- **Head**: Sigmoid cho từng nhãn (multi-label)
- **Loss**: `BCEWithLogitsLoss`
- **Training**:
  - Epochs: 3
  - Batch size: train 16 / val 32
  - Learning rate: 2e-5
  - Warmup ratio: 0.1

---

## 📌 Threshold tuning (per-label)

Thay vì dùng threshold 0.5 cho tất cả nhãn, project tối ưu **threshold riêng** để tăng F1, đặc biệt hữu ích cho nhãn hiếm.

| Label         | Best Threshold |
| ------------- | -------------- |
| toxic         | 0.90           |
| obscene       | 0.90           |
| insult        | 0.85           |
| severe_toxic  | 0.45           |
| identity_hate | 0.45           |
| threat        | 0.70           |

---

## 📊 Kết quả

- **Micro F1**: 0.7984
- **Macro F1**: 0.7087
- **Weighted F1**: 0.8009

> Macro F1 thấp hơn do các nhãn hiếm khó học và dữ liệu mất cân bằng.

---

## 🔗 Demo

- **Gradio**: [Demo Link](https://huggingface.co/spaces/njzozo/jigsaw-toxic-comment-classification-gradio)
- **FastAPI**: [API Link](https://huggingface.co/spaces/njzozo/jigsaw-toxic-comment-classification-fastapi)

---

## 🎥 Video Demo

- **YouTube**: [Watch Demo](https://youtu.be/yHNbGH7srAE)

---

## 📄 Report

- **DOCX**: [Project Report](https://github.com/trinhnguyen29/Jigsaw-Toxic-Comment-Classification/blob/main/b%C3%A1o-c%C3%A1o.docx)

---

## 🚀 Cài môi trường

```bash
# Cài thư viện torch với cu129
%pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu129

# Cài các thư viện khác
%pip install transformers datasets scikit-learn pandas numpy tqdm
```
