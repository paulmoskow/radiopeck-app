import json
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from sentence_transformers import SentenceTransformer

D = "model_onnx"
# utf-8-sig: на случай, если редактор добавил BOM в начало файла
queries = [l.strip() for l in open("tools/queries.txt", encoding="utf-8-sig") if l.strip()]

tok = Tokenizer.from_file(f"{D}/tokenizer.json")
sess = ort.InferenceSession(f"{D}/model.onnx", providers=["CPUExecutionProvider"])
st = SentenceTransformer("intfloat/multilingual-e5-small")  # эталон из PyTorch

out = []
worst_vs_torch = 1.0   # sentence_embedding из ONNX против PyTorch
worst_vs_manual = 1.0  # sentence_embedding против ручного pooling по token_embeddings
raw_norms = []

for q in queries:
    text = "query: " + q                       # префикс обязателен для e5
    enc = tok.encode(text)                     # спецтокены <s> и </s> добавляются сами
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)

    token_emb, sent_emb = sess.run(
        ["token_embeddings", "sentence_embedding"],
        {"input_ids": ids, "attention_mask": mask},
    )

    raw_norms.append(float(np.linalg.norm(sent_emb[0])))   # норма «как есть» из модели
    emb = sent_emb[0] / np.linalg.norm(sent_emb[0])        # нормируем сами, как будем в Dart

    m = mask[..., None].astype(np.float32)                 # ручной mean pooling для проверки
    manual = (token_emb * m).sum(1)[0] / m.sum()
    manual = manual / np.linalg.norm(manual)

    ref = st.encode(text, normalize_embeddings=True)
    worst_vs_torch = min(worst_vs_torch, float(emb @ ref))
    worst_vs_manual = min(worst_vs_manual, float(emb @ manual))
    out.append({"query": q, "ids": enc.ids, "embedding": emb.tolist()})

print(f"запросов: {len(out)}")
print(f"худший cosine ONNX vs PyTorch:      {worst_vs_torch:.6f}  (нужно > 0.9999)")
print(f"худший cosine ONNX vs ручной pooling: {worst_vs_manual:.6f}  (нужно > 0.9999)")
print(f"норма sentence_embedding до нормировки: min {min(raw_norms):.4f}, max {max(raw_norms):.4f}")
json.dump(out, open("tools/reference.json", "w", encoding="utf-8"), ensure_ascii=False)