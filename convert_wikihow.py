# convert_wikihow.py
import pandas as pd
import json, os

IN_PATH  = os.path.expanduser("~/Desktop/AdaptiveRAG/corpus/wikihow/raw/wikihow.csv")
OUT_PATH = os.path.expanduser("~/Desktop/AdaptiveRAG/corpus/wikihow/raw/wikihow.json")

print("[INFO] Converting CSV → JSON...")
df   = pd.read_csv(IN_PATH)
data = df.to_dict(orient="records")

with open(OUT_PATH, "w") as f:
    json.dump(data, f, indent=2)

print(f"✅ WikiHow saved    → {OUT_PATH}")
print(f"   Total articles  : {len(data)}")
print(f"   Sample title    : {data[0]['title']}")
print(f"   Sample keys     : {list(data[0].keys())}")
print(f"\n   First article preview:")
for k, v in data[0].items():
    val = str(v)[:100]
    print(f"   {k:20s} : {val}")
