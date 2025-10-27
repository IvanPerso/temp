import json
import os
from decord import VideoReader, cpu
from PIL import Image
import matplotlib.pyplot as plt

# --- 설정 ---
kf_cache = "/home/wlgh8749/TempMe_mine/tvr/dataloaders/kframe_json/clip_kf_test.json"
out_dir = "/home/wlgh8749/TempMe_mine/tvr/dataloaders/kframe_json/kf_debug_grid"
os.makedirs(out_dir, exist_ok=True)

# --- JSON 로드 ---
with open(kf_cache, "r", encoding="utf-8") as f:
    cache = json.load(f)

# --- 특정 비디오 확인 (첫 번째 예시) ---
key = list(cache.keys())[2]   # 첫 번째 비디오 ID
entry = cache[key]
vpath = entry["video_path"]
picked_indices = entry["picked_indices"]

print(f"Check video: {vpath}")
print(f"Picked frame indices: {picked_indices}")

# --- 비디오 로드 ---
vr = VideoReader(vpath, ctx=cpu(0))

frames = []
for idx in picked_indices:
    if idx < len(vr):
        frame = vr[idx].asnumpy()
        img = Image.fromarray(frame)
        frames.append(img)

# --- grid로 시각화 ---
n = len(frames)
cols = min(6, n)  # 한 줄에 6개까지
rows = (n + cols - 1) // cols

fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
axes = axes.flatten()

for i, ax in enumerate(axes):
    if i < n:
        ax.imshow(frames[i])
        ax.set_title(f"{picked_indices[i]}", fontsize=8)
    ax.axis("off")

plt.tight_layout()
out_path = os.path.join(out_dir, f"{entry['video_id']}_grid.jpg")
plt.savefig(out_path)
plt.show()

print(f"[SAVED] {out_path}")
