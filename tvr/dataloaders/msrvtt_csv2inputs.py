# msrvtt_csv_to_inputs.py
import os, json, argparse, csv
from os.path import join, exists, splitext

VIDEO_EXTS = [".mp4", ".webm", ".mkv", ".avi", ".mov", ".m4v", ".mpg", ".mpeg"]

def scan_videos(video_root):
    vids = {}
    for root, _, files in os.walk(video_root):
        for fn in files:
            low = fn.lower()
            if any(low.endswith(ext) for ext in VIDEO_EXTS):
                stem = splitext(fn)[0]  # e.g., "video1234"
                path = join(root, fn)
                # 같은 id가 여러 개면 첫 번째를 사용(필요시 정책 바꾸세요)
                if stem not in vids:
                    vids[stem] = path
    return vids

def read_msrvtt_csv(csv_path, video_col=("video", "video_id", "vid", "id")):
    """CSV에서 video id 컬럼을 찾아 고유 video id 리스트를 만든다."""
    uniq = []
    seen = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # 컬럼명 후보 중 존재하는 것 사용
        vcol = None
        for c in video_col:
            if c in reader.fieldnames:
                vcol = c; break
        if vcol is None:
            raise KeyError(f"영상 id 컬럼을 찾지 못했습니다. CSV 헤더: {reader.fieldnames}")

        for row in reader:
            vid = row[vcol]
            if vid not in seen:
                seen.add(vid)
                uniq.append(vid)
    return uniq

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="MSRVTT_train.9k.csv or MSRVTT_JSFUSION_test.csv")
    ap.add_argument("--video_path", required=True, help="비디오 루트 디렉토리")
    ap.add_argument("--out_videos_json", required=True)
    ap.add_argument("--out_segments_json", required=True)
    args = ap.parse_args()

    print(f"[INFO] scanning videos under: {args.video_path}")
    videos_map = scan_videos(args.video_path)

    print(f"[INFO] reading ids from: {args.csv}")
    video_ids = read_msrvtt_csv(args.csv)

    # videos.json: { vid: "/abs/path.mp4", ... } (존재하는 것만)
    videos_json = {}
    miss = 0
    for vid in video_ids:
        p = videos_map.get(vid, "")
        if p and exists(p):
            videos_json[vid] = p
        else:
            miss += 1
    if miss:
        print(f"[WARN] {miss}개 비디오는 파일을 찾지 못했습니다(스킵).")

    # segments.json: [["vid", null, null], ...]  (비디오 단위 유니크)
    segments_json = [[vid, None, None] for vid in videos_json.keys()]

    with open(args.out_videos_json, "w", encoding="utf-8") as f:
        json.dump(videos_json, f, indent=2, ensure_ascii=False)
    with open(args.out_segments_json, "w", encoding="utf-8") as f:
        json.dump(segments_json, f, indent=2, ensure_ascii=False)

    print(f"[OK] wrote {args.out_videos_json} ({len(videos_json)} vids)")
    print(f"[OK] wrote {args.out_segments_json} ({len(segments_json)} segments)")

if __name__ == "__main__":
    main()
