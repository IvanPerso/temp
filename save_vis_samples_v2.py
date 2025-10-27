# save_vis_samples.py
import os
import torch
from types import SimpleNamespace
from torchvision.utils import save_image

from tvr.dataloaders.dataloader_msrvtt_retrieval import MSRVTTDataset
from tvr.models.tokenization_clip import SimpleTokenizer as ClipTokenizer



# --- 경로/하이퍼파라미터를 환경에 맞게 설정 ---
ANNO_PATH="/home/wlgh8749/msrvtt_data/"
VIDEO_PATH = "/home/wlgh8749/MSRVTT/videos/all"
SUBSET = "val"          # 'val' 또는 'test' 중 사용중인 걸로
MAX_FRAMES = 12         # 최종 대표 프레임 개수
PRE_INTERVAL = 64       # 선샘플 프레임(잔상 생성용)
IMG_RES = 224
SAMPLES_TO_SAVE = 3     # 몇 개 샘플 볼지

# CLIP 정규화 역변환(저장용)
def denorm(x: torch.Tensor) -> torch.Tensor:
    # x: (B,3,H,W) 또는 (3,H,W)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], dtype=x.dtype, device=x.device).view(1,3,1,1)
    std  = torch.tensor([0.26862954, 0.26130258, 0.27577711], dtype=x.dtype, device=x.device).view(1,3,1,1)
    if x.dim() == 3:
        mean, std = mean[0], std[0]
    return (x * std) + mean

def main():
    tokenizer = ClipTokenizer()
    # 데이터로더 내부 config에서 쓰는 항목만 넘겨주면 됩니다.
    config = SimpleNamespace(pre_interval_frames=PRE_INTERVAL, debug_limit=0, trail_mode="overlay")

    dataset = MSRVTTDataset(
        subset=SUBSET,
        anno_path=ANNO_PATH,
        video_path=VIDEO_PATH,
        tokenizer=tokenizer,
        max_words=32,
        max_frames=MAX_FRAMES,
        video_framerate=1,
        image_resolution=IMG_RES,
        mode='all',
        config=config
    )

    out_root = "/home/wlgh8749/TempMe_mine/vis_samples_overlay"
    os.makedirs(out_root, exist_ok=True)

    for n in range(min(SAMPLES_TO_SAVE, len(dataset))):
        # __getitem__에서 최종 (12,3,H,W) 대표프레임을 이미 만들어줍니다.
        text_ids, text_mask, video_np, video_mask, idx, _ = dataset[n]

        vid = torch.from_numpy(video_np)   # (12,3,H,W), float32, normalized
        vid = denorm(vid).clamp(0.0, 1.0)  # 저장 가능한 [0,1]로

        sample_dir = os.path.join(out_root, f"sample_{n:02d}")
        os.makedirs(sample_dir, exist_ok=True)

        # 1) 프레임별 개별 저장
        for t in range(vid.size(0)):
            save_image(vid[t], os.path.join(sample_dir, f"frame_{t:02d}.png"))

        # 2) 12장을 한 장 그리드로 저장
        #   nrow=12 -> 가로로 12장 나열
        save_image(vid, os.path.join(sample_dir, "grid.png"), nrow=12)

        print(f"[saved] {sample_dir}/frame_00.png ... frame_11.png & grid.png")

if __name__ == "__main__":
    main()
