import faiss
import numpy as np
import json

# point this at one of the indexes build_index.py actually created
index_path = r"C:\Users\bsshr\Desktop\AdaptiveRAG\corpus\index\faiss_g1\wikihow_g1.index"
meta_path  = r"C:\Users\bsshr\Desktop\AdaptiveRAG\corpus\index\faiss_g1\wikihow_g1_meta.json"

index = faiss.read_index(index_path)
metas = json.load(open(meta_path))

print("ntotal:", index.ntotal)
print("num metas:", len(metas))

# reconstruct a few vectors back out of the FAISS index to inspect them
vecs = np.vstack([index.reconstruct(i) for i in range(5)])
print("shape:", vecs.shape)

sims = vecs @ vecs.T
print("cosine sims:\n", np.round(sims, 3))

# search: does the top hit for vector 0 come back as itself with score ~1.0?
D, I = index.search(vecs[:1], 5)
print("scores:", D)
print("indices:", I)