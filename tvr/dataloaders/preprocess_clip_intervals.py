# preprocess_clip_intervals.py
import argparse, json, os, sys
from os.path import exists, join
import numpy as np
import torch
from PIL import Image
from decord import VideoReader, cpu
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode

EPS = 1e-8
VIDEO_EXTS = [".mp4", ".webm", ".mkv", ".avi", ".mov", ".m4v", ".mpg", ".mpeg"]

# ----------------------------
# CLIP 로딩 & 임베딩
# ----------------------------
def load_clip_jit(ckpt_path, device):
    m = torch.jit.load(ckpt_path, map_location=torch.device("cuda:0")).eval()
    m.to(device)
    return m

@torch.no_grad()
def clip_embed_frames(clip_jit, frames_pil, device, transform, batch_size=64):
    embs = []
    for i in range(0, len(frames_pil), batch_size):
        chunk = frames_pil[i:i+batch_size]
        x = torch.stack([transform(im) for im in chunk]).to(device)
        if hasattr(clip_jit, "encode_image"):
            f = clip_jit.encode_image(x)
        else:
            f = clip_jit(x)
        f = f / (f.norm(dim=-1, keepdim=True) + EPS)
        embs.append(f.detach().cpu())
    return torch.cat(embs, 0)  # (T,D)

# ----------------------------
# 컷 분할(연속 코사인 유사도 최저부터 컷)
# ----------------------------
def pick_cuts_from_adj_sim(feats, k_segments=12, min_len=4):
    T = feats.shape[0]
    if T <= 1:
        return [0], [0, T]
    sim = (feats[1:] * feats[:-1]).sum(1).cpu().numpy()  # (T-1,)
    need = max(0, int(k_segments) - 1)
    order = np.argsort(sim).tolist()  # 작은 유사도(변화 큼)부터
    cuts = []
    for idx in order:
        cut = idx + 1
        if any(abs(cut - c) < min_len for c in cuts):
            continue
        left_len = cut - (cuts[-1] if cuts else 0)
        right_len = T - cut
        if left_len < min_len or right_len < min_len:
            continue
        cuts.append(cut)
        if len(cuts) >= need:
            break
    cuts = sorted(cuts)
    # 부족하면 균등 보충
    while len(cuts) < need:
        step = max(1, T // max(1, k_segments))
        cand = (len(cuts) + 1) * step
        if 0 < cand < T and cand not in cuts:
            cuts.append(cand)
        else:
            cand += 1
            if 0 < cand < T and cand not in cuts:
                cuts.append(cand)
        cuts = sorted(set(cuts))
    bounds = [0] + cuts + [T]
    return cuts, bounds

# ----------------------------
# 엔트로피 & 라플라시안 분산
# ----------------------------
def frame_entropy_and_lapvar(frames_pil, resize_hw=224, bins=32):
    ents, lapvars = [], []
    lap_kernel = torch.tensor([[0.,  1., 0.],
                               [1., -4., 1.],
                               [0.,  1., 0.]], dtype=torch.float32).view(1, 1, 3, 3)
    for im in frames_pil:
        g = im.convert("L").resize((resize_hw, resize_hw), Image.BICUBIC)
        arr = np.asarray(g, dtype=np.float32) / 255.0

        # Entropy
        hist, _ = np.histogram(arr, bins=bins, range=(0.0, 1.0))
        p = hist.astype(np.float32) + EPS
        p = p / p.sum()
        ent = -(p * np.log(p + EPS)).sum()
        ents.append(float(ent))

        # Laplacian variance
        x = torch.from_numpy(arr).view(1, 1, resize_hw, resize_hw)
        lap = torch.nn.functional.conv2d(x, lap_kernel, padding=1)
        m2 = (lap ** 2).mean().item()
        m1 = lap.mean().item()
        lapvar = float(m2 - m1 * m1)
        lapvars.append(lapvar)

    return np.asarray(ents, dtype=np.float32), np.asarray(lapvars, dtype=np.float32)

def _minmax_norm(x, eps=1e-8):
    x = np.asarray(x, dtype=np.float32)
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < eps:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)

def select_keyframes_hybrid(bounds, entropy_arr, lapvar_arr, alpha=0.5):
    keys = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i+1]
        if e <= s:
            keys.append(s); continue
        ent_seg = entropy_arr[s:e]
        lap_seg = lapvar_arr[s:e]
        ent_n = _minmax_norm(ent_seg)
        lap_n = _minmax_norm(lap_seg)
        score = alpha * ent_n + (1.0 - alpha) * lap_n
        j_local = int(np.argmax(score))
        keys.append(s + j_local)
    return keys

# ----------------------------
# anno_path + video_path → videos_dict & segments 생성
# ----------------------------
def _find_video_path(video_root, vid):
    """video_root/vid.{ext} 또는 하위 폴더를 탐색해서 첫 매칭 파일 반환."""
    # direct name match
    for ext in VIDEO_EXTS:
        cand = join(video_root, vid + ext)
        if exists(cand):
            return cand
    # scan subdirs (최대 한 번, 성능 고려)
    for root, _, files in os.walk(video_root):
        for fn in files:
            low = fn.lower()
            if any(low.endswith(ext) for ext in VIDEO_EXTS):
                name, ext = os.path.splitext(fn)
                if name == vid:  # exact id match
                    return join(root, fn)
    return None

def build_from_anno_video(anno_path, video_root):
    with open(anno_path, "r", encoding="utf-8") as f:
        ann = json.load(f)

    # ann 구조 가정: list of dicts
    # 필드 후보: video_id / id, start/s/e, end/e
    videos_dict = {}
    segments = []

    def _get(a, *keys, default=None):
        for k in keys:
            if k in a: return a[k]
        return default

    # video 목록 먼저 스캔 (경로 매핑)
    unique_vids = []
    for a in ann:
        vid = _get(a, "video_id", "vid", "id")
        if vid is None: 
            continue
        if vid not in unique_vids:
            unique_vids.append(vid)

    for vid in unique_vids:
        path = _find_video_path(video_root, vid)
        if path is None:
            print(f"[WARN] video file not found for id='{vid}' under '{video_root}'")
        videos_dict[vid] = path if path is not None else ""

    # segments 구성
    for a in ann:
        vid = _get(a, "video_id", "vid", "id")
        if vid is None or not videos_dict.get(vid):
            continue
        s = _get(a, "start", "s", default=None)
        e = _get(a, "end", "e", default=None)
        # 숫자 변환 시도
        try:
            s = None if s is None else float(s)
        except: s = None
        try:
            e = None if e is None else float(e)
        except: e = None
        segments.append([vid, s, e])

    if not segments:
        # 어노테이션에 구간이 없다면 비디오 전체로 구성
        segments = [[vid, None, None] for vid in unique_vids if videos_dict.get(vid)]

    # 비디오 경로가 비어있는 경우 제거
    segments = [seg for seg in segments if videos_dict.get(seg[0])]
    # dict에서 빈 경로는 제거
    videos_dict = {k: v for k, v in videos_dict.items() if v}

    return videos_dict, segments

# ----------------------------
# 메인
# ----------------------------
def main():
    p = argparse.ArgumentParser()
    # (A) 기존 JSON 방식
    p.add_argument("--videos_json", default="/home/wlgh8749/TempMe_mine/tvr/dataloaders/csv2input/videos_train.json", help="{'vid':'/abs/path.mp4', ...}")
    p.add_argument("--segments_json", default="/home/wlgh8749/TempMe_mine/tvr/dataloaders/csv2input/segments_train.json", help='[["vid", s, e], ...] (optional)')
    # (B) anno+video 루트 방식
    p.add_argument("--anno_path", default=None, help="annotation file (json list of dicts)")
    p.add_argument("--video_path", default="/home/wlgh8749/MSRVTT/videos/all", help="video root directory")
    # 공통
    p.add_argument("--clip_jit", default="ViT-B-32.pt")
    p.add_argument("--out", default="sampled128_clip_kf_cache.json")
    p.add_argument("--k", type=int, default=12, help="최종 키프레임 개수")
    p.add_argument("--t_raw", type=int, default=128, help="선샘플 프레임 수")
    p.add_argument("--min_len", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # 엔트로피/라플라시안 하이퍼
    p.add_argument("--entropy_bins", type=int, default=32)
    p.add_argument("--entropy_size", type=int, default=224)
    p.add_argument("--alpha_entropy", type=float, default=0.5,
                   help="혼합 가중치: score = alpha*Entropy + (1-alpha)*LaplacianVar")
    args = p.parse_args()

    # ---------------- 선택적 입력 해석 ----------------
    videos_dict, segments = None, None

    # 우선순위 1: anno_path + video_path
    if args.anno_path is not None and args.video_path is not None:
        if not exists(args.anno_path):
            print(f"[ERROR] --anno_path not found: {args.anno_path}")
            sys.exit(1)
        if not os.path.isdir(args.video_path):
            print(f"[ERROR] --video_path is not a directory: {args.video_path}")
            sys.exit(1)
        videos_dict, segments = build_from_anno_video(args.anno_path, args.video_path)

    # 우선순위 2: videos_json (+segments_json)
    elif args.videos_json:
        if not exists(args.videos_json):
            print(f"[ERROR] --videos_json not found: {args.videos_json}")
            sys.exit(1)
        with open(args.videos_json, "r", encoding="utf-8") as f:
            videos_dict = json.load(f)
        if args.segments_json and os.path.isfile(args.segments_json):
            with open(args.segments_json, "r", encoding="utf-8") as f:
                segments = json.load(f)
        else:
            segments = [[vid, None, None] for vid in videos_dict.keys()]
    else:
        print("[ERROR] You must provide either (--anno_path & --video_path) OR (--videos_json [--segments_json]).")
        sys.exit(1)

    if not videos_dict or not segments:
        print("[ERROR] No videos/segments resolved.")
        sys.exit(1)

    device = torch.device("cuda")
    clip_jit = load_clip_jit(args.clip_jit, device)

    clip_eval_transform = Compose([
        Resize(224, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(224),
        lambda image: image.convert("RGB"),
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073),
                  (0.26862954, 0.26130258, 0.27577711)),
    ])

    cache = {}
    for (vid, s, e) in segments:
        vpath = videos_dict.get(vid, "")
        if not vpath or not exists(vpath):
            print(f"[SKIP] not found: {vpath} (vid={vid})")
            continue

        vr = VideoReader(vpath, ctx=cpu(0))
        fps = float(vr.get_avg_fps()) if vr.get_avg_fps() is not None else 30.0

        # 초 → 프레임 인덱스
        if s is None: f_start = 0
        else:
            try: s = max(0, float(s))
            except: s = 0.0
            f_start = int(s * fps)
        if e is None: f_end = len(vr) - 1
        else:
            try: e = max(0, float(e))
            except: e = None
            if e is None: f_end = len(vr) - 1
            else:
                if s is not None and e == s: e = s + 1.0
                f_end = min(int(e * fps), len(vr) - 1)
        if f_end < f_start: f_start, f_end = f_end, f_start

        if f_end - f_start + 1 <= 0:
            print(f"[WARN] empty range: {vid}, {s}-{e}")
            continue

        # 균등 샘플 T_raw
        sample_pos = list(np.linspace(f_start, f_end, num=args.t_raw, dtype=int))
        frames_np = vr.get_batch(sample_pos).asnumpy()
        frames_pil = [Image.fromarray(f) for f in frames_np]

        # (1) CLIP 임베딩 → 컷 분할
        feats = clip_embed_frames(clip_jit, frames_pil, device, clip_eval_transform)  # (T_raw,D)
        _, bounds = pick_cuts_from_adj_sim(feats, k_segments=args.k, min_len=args.min_len)

        # (2) 엔트로피 + 라플라시안 분산 → 인터벌 내 혼합 점수 최대 프레임 선택
        ent_arr, lap_arr = frame_entropy_and_lapvar(
            frames_pil, resize_hw=args.entropy_size, bins=args.entropy_bins
        )  # (T_raw,), (T_raw,)
        key_idx_local = select_keyframes_hybrid(
            bounds, ent_arr, lap_arr, alpha=args.alpha_entropy
        )  # (k,) 0..T_raw-1

        picked_indices = [ int(sample_pos[i]) for i in key_idx_local ]  # 절대 프레임 인덱스

        key = f"{vid}|{'' if s is None else int(s)}|{'' if e is None else int(e)}"
        cache[key] = {
            "video_id": vid,
            "s": None if s is None else (int(s) if float(s).is_integer() else float(s)),
            "e": None if e is None else (int(e) if float(e).is_integer() else float(e)),
            "picked_indices": picked_indices,
            "t_raw": args.t_raw,
            "k": args.k,
            "min_len": args.min_len,
            "key_mode": "hybrid_entropy_lapvar",
            "entropy_bins": args.entropy_bins,
            "entropy_size": args.entropy_size,
            "alpha_entropy": args.alpha_entropy,
            "video_path": vpath
        }
        print(f"[OK] {key} -> {len(picked_indices)} frames (hybrid α={args.alpha_entropy:.2f})")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    print(f"[DONE] wrote cache to {args.out} (items={len(cache)})")

if __name__ == "__main__":
    main()
