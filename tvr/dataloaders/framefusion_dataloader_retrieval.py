from __future__ import absolute_import
from __future__ import division
from __future__ import unicode_literals
from __future__ import print_function

from os.path import exists

import random
import numpy as np
from torch.utils.data import Dataset

import torch
from PIL import Image, ImageFilter
from decord import VideoReader, cpu
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode, ToPILImage, ColorJitter, RandomHorizontalFlip, RandomResizedCrop
import tvr.dataloaders.video_transforms as video_transforms
from .random_erasing import RandomErasing
import torch.nn.functional as F
import math

class RetrievalDataset(Dataset):
    """General dataset."""

    def __init__(
            self,
            subset,
            anno_path,
            video_path,
            tokenizer,
            max_words=30,
            max_frames=12,
            video_framerate=1,
            image_resolution=224,
            mode='all',
            config=None
    ):
        self.subset = subset
        self.anno_path = anno_path
        self.video_path = video_path
        self.tokenizer = tokenizer
        self.max_words = max_words
        self.max_frames = max_frames
        self.video_framerate = video_framerate
        self.image_resolution = image_resolution
        self.mode = mode  # all/text/vision
        self.config = config

        self.video_dict, self.sentences_dict = self._get_anns(self.subset)

        self.video_list = list(self.video_dict.keys())
        self.sample_len = 0

        self.pre_interval_frames = int(getattr(self.config, 'pre_interval_frames', 64) or 64)  # 선샘플 T
        self.final_frames = int(self.max_frames)  # 최종 모델 입력 프레임 수(기존 args.max_frames)

        # 추가: trail_mode (trail vs diff vs overlay)
        self.trail_mode = getattr(self.config, 'trail_mode', 'trail')  # 'trail' or 'diff'

        print("Video number: {}".format(len(self.video_dict)))
        print("Total Pairs: {}".format(len(self.sentences_dict)))

        from .rawvideo_util import RawVideoExtractor
        self.rawVideoExtractor = RawVideoExtractor(framerate=video_framerate, size=image_resolution)
        self.transform = Compose([
            Resize(image_resolution, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(image_resolution),
            lambda image: image.convert("RGB"),
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])
        self.tsfm_dict = {
            'clip_test': Compose([
                Resize(image_resolution, interpolation=InterpolationMode.BICUBIC),
                CenterCrop(image_resolution),
                lambda image: image.convert("RGB"),
                ToTensor(),
                Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ]),
            'clip_train': Compose([
                RandomResizedCrop(image_resolution, scale=(0.5, 1.0)),
                RandomHorizontalFlip(),
                lambda image: image.convert("RGB"),
                ToTensor(),
                Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ])
        }
        self.SPECIAL_TOKEN = {"CLS_TOKEN": "<|startoftext|>", "SEP_TOKEN": "<|endoftext|>",
                              "MASK_TOKEN": "[MASK]", "UNK_TOKEN": "[UNK]", "PAD_TOKEN": "[PAD]"}
        self.image_resolution = image_resolution
        if self.mode in ['all', 'text']:
            self.sample_len = len(self.sentences_dict)
        else:
            self.sample_len = len(self.video_list)
        self.aug_transform = video_transforms.create_random_augment(
            input_size=(self.image_resolution, self.image_resolution),
            auto_augment='rand-m7-n4-mstd0.5-inc1',
            interpolation='bicubic',
        )

    def __len__(self):
        return self.sample_len

    def __aug_transform(self, buffer):
        _aug_transform = video_transforms.create_random_augment(
            input_size=(self.image_resolution, self.image_resolution),
            auto_augment='rand-m7-n4-mstd0.5-inc1',
            interpolation='bicubic',
        )
        buffer = _aug_transform(buffer)
        return buffer
        buffer = [ToTensor()(img) for img in buffer]
        buffer = torch.stack(buffer)  # T C H W
        buffer = buffer.permute(1, 0, 2, 3)  # T H W C -> C T H W.
        # Perform data augmentation.
        scl, asp = (
            [0.08, 1.0],
            [0.75, 1.3333],
        )

        buffer = spatial_sampling(
            buffer,
            spatial_idx=-1,
            min_scale=256,
            max_scale=320,
            crop_size=224,
            random_horizontal_flip=True,
            inverse_uniform_sampling=False,
            aspect_ratio=asp,
            scale=scl,
            motion_shift=False
        )
        buffer = buffer.permute(1, 0, 2, 3)
        buffer = [ToPILImage()(frame) for frame in buffer]
        return buffer
        erase_transform = RandomErasing(
            0.25,
            mode='pixel',
            max_count=1,
            num_splits=1,
            device="cpu",
        )
        buffer = buffer.permute(1, 0, 2, 3)
        buffer = erase_transform(buffer)
        buffer = [ToPILImage()(frame) for frame in buffer]
        return buffer

    def _get_anns(self, subset='train'):
        raise NotImplementedError

    def _get_text(self, caption):
        if len(caption) == 3:
            _caption_text, s, e = caption
        else:
            raise NotImplementedError

        if isinstance(_caption_text, list):
            caption_text = random.choice(_caption_text)
        else:
            caption_text = _caption_text

        words = self.tokenizer.tokenize(caption_text)

        if self.subset == "train" and 0:
            if random.random() < 0.5:
                new_words = []
                for idx in range(len(words)):
                    if random.random() < 0.8:
                        new_words.append(words[idx])
                words = new_words

        words = [self.SPECIAL_TOKEN["CLS_TOKEN"]] + words
        total_length_with_CLS = self.max_words - 1
        if len(words) > total_length_with_CLS:
            words = words[:total_length_with_CLS]
        words = words + [self.SPECIAL_TOKEN["SEP_TOKEN"]]

        input_ids = self.tokenizer.convert_tokens_to_ids(words)
        input_mask = [1] * len(input_ids)

#         while len(input_ids) < self.max_words:
        while len(input_ids) < self.max_words:
            input_ids.append(0)
            input_mask.append(0)
        assert len(input_ids) == self.max_words
        assert len(input_mask) == self.max_words

        input_ids = np.array(input_ids)
        input_mask = np.array(input_mask)

        return input_ids, input_mask, s, e

    def _get_rawvideo(self, video_id, s=None, e=None):
        video_mask = np.zeros(self.max_frames, dtype=np.long)
        max_video_length = 0

        # T x 3 x H x W
        video = np.zeros((self.max_frames, 3, self.rawVideoExtractor.size, self.rawVideoExtractor.size), dtype=np.float)

        if s is None:
            start_time, end_time = None, None
        else:
            start_time = int(s)
            end_time = int(e)
            start_time = start_time if start_time >= 0. else 0.
            end_time = end_time if end_time >= 0. else 0.
            if start_time > end_time:
                start_time, end_time = end_time, start_time
            elif start_time == end_time:
                end_time = end_time + 1
        video_path = self.video_dict[video_id]

        raw_video_data = self.rawVideoExtractor.get_video_data(video_path, start_time, end_time)
        raw_video_data = raw_video_data['video']

        if len(raw_video_data.shape) > 3:
            # L x T x 3 x H x W

            if self.max_frames < raw_video_data.shape[0]:
                sample_indx = np.linspace(0, raw_video_data.shape[0] - 1, num=self.max_frames, dtype=int)
                video_slice = raw_video_data[sample_indx, ...]
            else:
                video_slice = raw_video_data

            video_slice = self.rawVideoExtractor.process_frame_order(video_slice, frame_order=0)

            slice_len = video_slice.shape[0]
            max_video_length = max_video_length if max_video_length > slice_len else slice_len
            if slice_len < 1:
                pass
            else:
                video[:slice_len, ...] = video_slice
        else:
            print("video path: {} error. video id: {}".format(video_path, video_id))

        video_mask[:max_video_length] = [1] * max_video_length

        return video, video_mask

    # def _get_rawvideo_dec(self, video_id, s=None, e=None, force_frames=None):
    #     # speed up video decode via decord.
    #     T = int(force_frames) if force_frames is not None else int(self.max_frames)
    #     video_mask = np.zeros(T, dtype=np.int64)
    #     max_video_length = 0
    #     video = np.zeros((T, 3, self.image_resolution, self.image_resolution), dtype=np.float32)
    #
    #     if s is None:
    #         start_time, end_time = None, None
    #     else:
    #         start_time = int(s)
    #         end_time = int(e)
    #         start_time = max(0, start_time)
    #         end_time = max(0, end_time)
    #         if start_time > end_time:
    #             start_time, end_time = end_time, start_time
    #         elif start_time == end_time:
    #             end_time = start_time + 1
    #
    #     video_path = self.video_dict[video_id]
    #     if not exists(video_path):
    #         print(f"[ERROR] not found: {video_path}")
    #         raise FileNotFoundError(video_path)
    #
    #     vreader = VideoReader(video_path, ctx=cpu(0))
    #     fps = float(vreader.get_avg_fps())
    #     f_start = 0 if start_time is None else int(start_time * fps)
    #     f_end = int(min((int(end_time * fps) if end_time is not None else len(vreader) - 1), len(vreader) - 1))
    #     num_frames = max(0, f_end - f_start + 1)
    #
    #     if num_frames > 0:
    #         sample_pos = list(np.linspace(f_start, f_end, num=T, dtype=int))
    #         assert len(sample_pos) == T
    #
    #         print(f"[DEBUG][{video_id}] max_frames={T}, fps={fps:.2f}, "
    #               f"f_start={f_start}, f_end={f_end}, raw_frames={num_frames}, sampled={len(sample_pos)}")
    #         print(f"[DEBUG][{video_id}] sample_pos head: {sample_pos[:10]} ... tail: {sample_pos[-10:]}")
    #
    #         frames_np = vreader.get_batch(sample_pos).asnumpy()
    #         patch_images = [Image.fromarray(f) for f in frames_np]
    #
    #         if self.subset == "train":
    #             patch_images = self.aug_transform(patch_images)
    #
    #         patch_images = torch.stack([self.transform(img) for img in patch_images])  # (T,3,H,W)
    #         slice_len = patch_images.shape[0]
    #         max_video_length = max(max_video_length, slice_len)
    #         if slice_len > 0:
    #             video[:slice_len, ...] = patch_images.numpy()
    #     else:
    #         print(f"[WARN][{video_id}] empty range: f_start={f_start}, f_end={f_end}")
    #
    #     video_mask[:max_video_length] = 1
    #     print(f"[DEBUG][{video_id}] final video tensor shape: {video.shape}, mask sum={int(video_mask.sum())}")
    #     return video, video_mask

    def _score_motion_ssim_clarity(
        self,
        frames_pil,                  # 길이 T 의 PIL.Image 리스트 (64장)
        bins: int = 32,
        w_motion: float = 0.5,
        w_ssim: float = 0.3,
        w_clarity: float = 0.2,
        clarity_mix: float = 0.5,    # entropy vs sharpness mixing (0~1)
        eps: float = 1e-8,
    ):
        """
        모션(차분) + (1-NCC) + (엔트로피/선명도) 가중합 스코어를 프레임별로 계산하여 리턴.
        반환: (T,) torch.FloatTensor  (0~1 정규화된 score)
        """
        # (H,W,3) → (T,3,H,W) float32 in [0,1]
        np_frames = [np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0 for img in frames_pil]
        arr = np.stack(np_frames, axis=0)                    # (T,H,W,3)
        x = torch.from_numpy(arr).permute(0,3,1,2)           # (T,3,H,W)
        T, _, H, W = x.shape

        # 0) grayscale 0~1
        gray = 0.2989 * x[:,0] + 0.5870 * x[:,1] + 0.1140 * x[:,2]  # (T,H,W)

        # 1) motion (L1 diff)
        if T > 1:
            diff = (x[1:] - x[:-1]).abs().mean(dim=(1,2,3))         # (T-1,)
            motion = torch.cat([diff[:1], diff], dim=0)             # (T,)
        else:
            motion = torch.zeros(T)

        # 2) 1 - NCC (SSIM proxy)
        g = gray.view(T, -1)
        g_mean = g.mean(dim=1, keepdim=True)
        g_std  = g.std(dim=1, unbiased=False, keepdim=True) + eps
        g_z    = (g - g_mean) / g_std
        if T > 1:
            ncc = (g_z[1:] * g_z[:-1]).mean(dim=1)                  # (T-1,)
            one_minus_ncc = torch.cat([1-ncc[:1], 1-ncc], dim=0)
        else:
            one_minus_ncc = torch.zeros(T)

        # 3) sharpness (Laplacian var) + entropy
        lap_kernel = torch.tensor([[0.,  1., 0.],
                                   [1., -4., 1.],
                                   [0.,  1., 0.]], dtype=torch.float32).view(1,1,3,3)
        lap = torch.nn.functional.conv2d(gray.unsqueeze(1), lap_kernel, padding=1)
        sharpness = lap.pow(2).mean(dim=(1,2,3)) - lap.mean(dim=(1,2,3)).pow(2)

        ent_list = []
        for t in range(T):
            h = torch.histc(gray[t], bins=bins, min=0.0, max=1.0) + eps
            p = h / h.sum()
            ent = -(p * (p+eps).log()).sum()
            ent_list.append(ent)
        entropy = torch.stack(ent_list)
        entropy = entropy / (math.log(bins) + eps)

        # 4) normalize & mix
        def _norm(v):
            v = v - v.min()
            return v / (v.max() + eps) if float(v.max()) > 0 else torch.zeros_like(v)

        motion_n = _norm(motion)
        ncc_n    = _norm(one_minus_ncc)
        sharp_n  = _norm(sharpness)
        ent_n    = _norm(entropy)

        clarity  = clarity_mix * ent_n + (1.0 - clarity_mix) * sharp_n
        score    = w_motion * motion_n + w_ssim * ncc_n + w_clarity * clarity
        return _norm(score)

    # --- Trail 합성(클래스 메서드) ---
    def _compose_trail(self, frames_PIL, center_idx: int, alpha: float = 0.7, sigma: float = 1.0):
        L = len(frames_PIL)
        if L == 1:
            return frames_PIL[0]
        np_frames = [np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0 for img in frames_PIL]
        H, W, C = np_frames[0].shape
        offsets = np.arange(L, dtype=np.float32) - float(center_idx)
        gauss_w = np.exp(-0.5 * (offsets / (sigma + 1e-8))**2)
        max_off = max(1.0, float(np.abs(offsets).max()))
        linear_w = 1.0 - (np.abs(offsets) / max_off)
        w = alpha * gauss_w + (1.0 - alpha) * linear_w
        w = np.clip(w, 0.0, None)
        w = w / (w.sum() + 1e-8)
        acc = np.zeros((H, W, C), dtype=np.float32)
        for f, ww in zip(np_frames, w):
            acc += ww * f
        acc = np.clip(acc, 0.0, 1.0)
        out = (acc * 255.0 + 0.5).astype(np.uint8)
        return Image.fromarray(out, mode="RGB")

    # --- Difference Highlighting 합성(클래스 메서드) ---
    def _compose_diff_highlight(self, frames_PIL, center_idx: int,
                                alpha_time: float = 0.7, sigma_time: float = 1.0,
                                beta_motion: float = 0.6, tau: float = 0.02,
                                gamma: float = 0.7, blur_radius: int = 2,
                                out_hw: int = 224):
        """Difference Highlighting 합성"""
        L = len(frames_PIL)
        if L == 1:
            return frames_PIL[0]

        frames_np = []
        for im in frames_PIL:
            imr = im.convert("RGB").resize((out_hw, out_hw), Image.BICUBIC)
            frames_np.append(np.asarray(imr, dtype=np.float32) / 255.0)
        frames_np = np.stack(frames_np, axis=0)
        key = frames_np[center_idx]

        offs = np.arange(L, dtype=np.float32) - float(center_idx)
        gauss_t = np.exp(-0.5 * (offs / (sigma_time + 1e-8))**2)
        max_off = max(1.0, float(np.abs(offs).max()))
        linear_t = 1.0 - (np.abs(offs) / max_off)
        w_time = alpha_time * gauss_t + (1.0 - alpha_time) * linear_t
        w_time = np.clip(w_time, 0.0, None) + 1e-8

        diffs = np.mean(np.abs(frames_np - key[None, ...]), axis=3)
        masks = []
        for t in range(L):
            m = np.maximum(diffs[t] - tau, 0.0)
            m = np.power(m, gamma)
            if blur_radius > 0:
                m_img = Image.fromarray((m * 255.0).astype(np.uint8))
                m_img = m_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                m = np.asarray(m_img, dtype=np.float32) / 255.0
            masks.append(m)
        masks = np.stack(masks, axis=0)

        w = masks * w_time[:, None, None]
        w_norm = w / (np.sum(w, axis=0, keepdims=True) + 1e-8)

        dyn = np.sum(w_norm[..., None] * frames_np, axis=0)
        out = (1.0 - beta_motion) * key + beta_motion * dyn
        out = np.clip(out, 0.0, 1.0)
        out = (out * 255.0 + 0.5).astype(np.uint8)
        return Image.fromarray(out, mode="RGB")

    def _compose_overlay(
        self,
        frames_PIL,
        center_idx: int,
        alpha_time: float = 0.7,   # trail 만들 때 시간 가중(gauss+linear) 혼합
        sigma_time: float = 1.0,
        lam: float = 0.30,         # overlay 세기 λ (0~1): 0.2~0.35 권장
        tau: float = 0.03,         # 모션 임계값 (작을수록 더 많은 영역이 잔상 허용)
        gamma: float = 0.6,        # 마스크 감마 (작을수록 넓게/부드럽게)
        blur_radius: int = 2,      # 마스크 블러
        out_hw: int = 224,
    ):
        """
        Overlay 모드:
        1) 인터벌 frame들로 trail(잔상) 이미지를 먼저 생성
        2) key(중앙 프레임)과의 차이를 이용해 모션 마스크 M 생성
        3) out = (1-λM)*key + (λM)*trail  로 합성 (배경은 거의 그대로, 모션만 연하게)
        """
        L = len(frames_PIL)
        if L == 1:
            return frames_PIL[0]

        # 1) PIL -> np float [0,1] (정사각 리사이즈)
        frames_np = []
        for im in frames_PIL:
            imr = im.convert("RGB").resize((out_hw, out_hw), Image.BICUBIC)
            frames_np.append(np.asarray(imr, dtype=np.float32) / 255.0)
        frames_np = np.stack(frames_np, axis=0)                 # (L,H,W,3)
        key = frames_np[center_idx]                             # (H,W,3)

        # 2) trail 이미지 만들기 (기존 trail 합성 재사용)
        trail_pil = self._compose_trail(frames_PIL, center_idx, alpha=alpha_time, sigma=sigma_time)
        trail = np.asarray(trail_pil.convert("RGB").resize((out_hw, out_hw), Image.BICUBIC), dtype=np.float32) / 255.0

        # 3) 시간 가중 (gauss + linear)
        offs = np.arange(L, dtype=np.float32) - float(center_idx)
        gauss_t = np.exp(-0.5 * (offs / (sigma_time + 1e-8))**2)
        max_off = max(1.0, float(np.abs(offs).max()))
        linear_t = 1.0 - (np.abs(offs) / max_off)
        w_time = (0.5 * gauss_t + 0.5 * linear_t)  # 내부적으로 반반 섞음
        w_time = np.clip(w_time, 0.0, None)
        w_time = w_time / (w_time.sum() + 1e-8)    # (L,)

        # 4) 모션 마스크 M 만들기 (key와의 채널 평균 abs diff)
        diffs = np.mean(np.abs(frames_np - key[None, ...]), axis=3)  # (L,H,W)
        D = np.tensordot(w_time, diffs, axes=(0, 0))                 # (H,W) 시간 가중 평균
        M = np.maximum(D - tau, 0.0)
        M = np.power(M, gamma)

        if blur_radius > 0:
            M_img = Image.fromarray((np.clip(M,0,1)*255.0).astype(np.uint8))
            M_img = M_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            M = np.asarray(M_img, dtype=np.float32) / 255.0

        M = np.clip(M, 0.0, 1.0)[..., None]  # (H,W,1)

        # 5) Overlay 합성
        out = (1.0 - lam * M) * key + (lam * M) * trail
        out = np.clip(out, 0.0, 1.0)
        out = (out * 255.0 + 0.5).astype(np.uint8)
        return Image.fromarray(out, mode="RGB")

    def _get_rawvideo_dec(self, video_id, s=None, e=None):
        """
        수정 버전:
        - 비디오에서 균등하게 64프레임(sample_pos_64)을 뽑고,
        - 64프레임을 12개 인터벌로 균등 분할,
        - 각 인터벌에서 중앙 프레임을 '키프레임'으로 두고, 인터벌 내 모든 프레임을
          가중 합성(잔상/차분강조)하여 대표 1장 생성,
        - 최종 12장을 self.transform으로 변환하여 (12,3,H,W) 반환.
        """
        # -------- 설정값(원하면 조절) --------
        NUM_RAW = 64               # 내부 임시 프레임 수
        NUM_OUT = self.max_frames  # 최종 프레임 수(보통 12)
        ALPHA = 0.7                # 시간 가중 혼합 비율
        SIGMA = 1.0                # 가우시안 표준편차
        EPS = 1e-8

        # (NEW) diff 모드 하이퍼파라미터를 config로부터 읽기 + 기본값
        DIFF_BETA  = float(getattr(self.config, 'diff_beta', 0.6))   # 변화 합성 비율
        DIFF_TAU   = float(getattr(self.config, 'diff_tau', 0.02))   # 차분 임계값
        DIFF_GAMMA = float(getattr(self.config, 'diff_gamma', 0.7))  # 차분 감마
        DIFF_BLUR  = int(getattr(self.config, 'diff_blur', 2))

        # (NEW) overlay 모드 하이퍼파라미터 (config에서 읽기 + 기본값)
        OVER_LAMBDA = float(getattr(self.config, 'overlay_lambda', 0.30))
        OVER_TAU    = float(getattr(self.config, 'overlay_tau', 0.03))
        OVER_GAMMA  = float(getattr(self.config, 'overlay_gamma', 0.60))
        OVER_BLUR   = int(getattr(self.config, 'overlay_blur', 2))

        def _uniform_segments(total: int, segments: int):
            """0..total-1 인덱스를 segments개 균등 구간으로 분할하여 [(s,e), ...] 반환 (e는 포함)."""
            bounds = np.linspace(0, total, num=segments+1, dtype=int)
            out = []
            for i in range(segments):
                s = bounds[i]
                e = bounds[i+1] - 1
                if s > e:  # 안전장치
                    s, e = e, s
                out.append((s, e))
            return out

        def _compose_trail(self_local, frames_PIL, center_idx: int, alpha: float = 0.7, sigma: float = 1.0):
            """
            (기존 로컬 trail 함수) — 유지만 하고, 실제 호출은 self._compose_trail을 사용합니다.
            """
            L = len(frames_PIL)
            if L == 1:
                return frames_PIL[0]
            np_frames = [np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0 for img in frames_PIL]
            H, W, C = np_frames[0].shape
            offsets = np.arange(L, dtype=np.float32) - float(center_idx)
            gauss_w = np.exp(-0.5 * (offsets / (sigma + EPS))**2)
            max_off = max(1.0, float(np.abs(offsets).max()))
            linear_w = 1.0 - (np.abs(offsets) / max_off)
            w = alpha * gauss_w + (1.0 - alpha) * linear_w
            w = np.clip(w, 0.0, None)
            w_sum = float(w.sum() + EPS)
            w = w / w_sum
            acc = np.zeros((H, W, C), dtype=np.float32)
            for f, ww in zip(np_frames, w):
                acc += ww * f
            acc = np.clip(acc, 0.0, 1.0)
            out = (acc * 255.0 + 0.5).astype(np.uint8)
            return Image.fromarray(out, mode="RGB")

        # ------------------------ 기본 전처리 (시간 구간/경로/리더) ------------------------
        video_mask = np.zeros(self.max_frames, dtype=np.int64)
        max_video_length = 0

        # 최종 텐서 (12, 3, H, W)
        video = np.zeros((self.max_frames, 3, self.image_resolution, self.image_resolution), dtype=np.float32)

        if s is None:
            start_time, end_time = None, None
        else:
            start_time = int(s)
            end_time = int(e)
            start_time = max(0, start_time)
            end_time = max(0, end_time)
            if start_time > end_time:
                start_time, end_time = end_time, start_time
            elif start_time == end_time:
                end_time = start_time + 1

        video_path = self.video_dict[video_id]
        if not exists(video_path):
            print(f"[ERROR] not found: {video_path}")
            raise FileNotFoundError(video_path)

        vreader = VideoReader(video_path, ctx=cpu(0))
        fps = float(vreader.get_avg_fps())
        f_start = 0 if start_time is None else int(start_time * fps)
        f_end = int(min((int(end_time * fps) if end_time is not None else len(vreader) - 1), len(vreader) - 1))
        num_frames = max(0, f_end - f_start + 1)

        if num_frames <= 0:
            print(f"[WARN][{video_id}] empty range: f_start={f_start}, f_end={f_end}")
            print(f"[DEBUG][{video_id}] final video tensor shape: {video.shape}, mask sum={int(video_mask.sum())}")
            return video, video_mask

        # ------------------------ 64 프레임 균등 샘플링 ------------------------
        sample_pos_64 = list(np.linspace(f_start, f_end, num=NUM_RAW, dtype=int))
        assert len(sample_pos_64) == NUM_RAW

        print(f"[DEBUG][{video_id}] (TRAIL) fps={fps:.2f}, f_start={f_start}, f_end={f_end}, raw_frames={num_frames}")
        print(f"[DEBUG][{video_id}] (TRAIL) sample_pos_64 head: {sample_pos_64[:10]} ... tail: {sample_pos_64[-10:]}")

        frames_np = vreader.get_batch(sample_pos_64).asnumpy()
        frames64 = [Image.fromarray(f) for f in frames_np]

        # Train subset이면 동일하게 augmentation 적용 (원한다면 잔상 합성 전/후로 바꿀 수 있음)
        if self.subset == "train":
            frames64 = self.aug_transform(frames64)

        # ------------------------ 64 → 12 인터벌로 균등 분할 ------------------------
        intervals = _uniform_segments(total=NUM_RAW, segments=NUM_OUT)
        if self.trail_mode == 'diff':
            print(f"[INFO] trail_mode=diff (beta={DIFF_BETA}, tau={DIFF_TAU}, gamma={DIFF_GAMMA}, blur={DIFF_BLUR})")
        elif self.trail_mode == 'overlay':
            print(f"[INFO] trail_mode=overlay (lambda={OVER_LAMBDA}, tau={OVER_TAU}, gamma={OVER_GAMMA}, blur={OVER_BLUR})")
        else:
            print(f"[INFO] trail_mode=trail (alpha={ALPHA}, sigma={SIGMA})")

        # 디버그 출력
        itv_str = ", ".join([f"[{s},{e}]" for (s, e) in intervals])
        print(f"[DEBUG][{video_id}] (TRAIL) intervals(12): {itv_str}")

        # (NEW) 프레임별 스코어 계산
        scores_64 = self._score_motion_ssim_clarity(
            frames64,
            w_motion=0.5, w_ssim=0.3, w_clarity=0.2, clarity_mix=0.5
        )  # (64,)

        # ------------------------ 각 인터벌에서 대표 프레임 합성 ------------------------
        fused_pils = []
        key_indices_global = []
        for (s_idx, e_idx) in intervals:
            if e_idx < s_idx:
                e_idx = s_idx
            # 구간 내 최고 스코어 인덱스 선택
            seg_scores = scores_64[s_idx:e_idx+1]
            j_local = int(torch.argmax(seg_scores).item())
            j_global = s_idx + int(torch.argmax(seg_scores).item())
            mid_local = j_global - s_idx

            print(f"[SEG {s_idx:02d}] range=[{s_idx},{e_idx}] pick={j_global} (local={j_local}) "
                f"score={float(seg_scores.max()):.3f}")
            frames_interval = frames64[s_idx:e_idx+1]
            if len(frames_interval) == 0:
                fallback = frames64[max(0, min(s_idx, NUM_RAW-1))]
                fused_pils.append(fallback)
                key_indices_global.append(max(0, min(s_idx, NUM_RAW-1)))
                continue

            # ✅ 여기서 trail_mode로 분기만 추가 (주석은 유지)
            if getattr(self, 'trail_mode', 'trail') == 'diff':
                fused = self._compose_diff_highlight(
                    frames_interval, center_idx=mid_local,
                    alpha_time=ALPHA, sigma_time=SIGMA,
                    beta_motion=DIFF_BETA, tau=DIFF_TAU,
                    gamma=DIFF_GAMMA, blur_radius=DIFF_BLUR,
                    out_hw=self.image_resolution
                )
            elif getattr(self, 'trail_mode', 'trail') == 'overlay':
                fused = self._compose_overlay(
                    frames_interval, center_idx=mid_local,
                    alpha_time=ALPHA, sigma_time=SIGMA,
                    lam=OVER_LAMBDA, tau=OVER_TAU,
                    gamma=OVER_GAMMA, blur_radius=OVER_BLUR,
                    out_hw=self.image_resolution
                )
            else:
                fused = self._compose_trail(
                    frames_interval, center_idx=mid_local,
                    alpha=ALPHA, sigma=SIGMA
                )

            fused_pils.append(fused)
            key_indices_global.append(j_global)

        print(f"[DEBUG][{video_id}] (TRAIL) keyframe(global idx in 64): {key_indices_global}")

        # ------------------------ 12장 transform → (12,3,H,W) ------------------------
        patch_images = torch.stack([self.transform(img) for img in fused_pils])  # (12,3,H,W)
        slice_len = patch_images.shape[0]
        max_video_length = max(max_video_length, slice_len)
        if slice_len > 0:
            video[:slice_len, ...] = patch_images.numpy()

        video_mask[:max_video_length] = 1
        print(f"[DEBUG][{video_id}] (TRAIL) final video tensor shape: {video.shape}, mask sum={int(video_mask.sum())}")
        return video, video_mask


    def _intervals_from_frames(self, vid_tensor_T: np.ndarray,
                               min_len: int = 4,
                               target_segments: int = 12,
                               grid: int = 7):
        """
        vid_tensor_T: (T, 3, H, W) float32, normalized
        return: cuts(list[int]), intervals(list[(s,e)]), keyframes(list[int])
        """
        x = torch.from_numpy(vid_tensor_T)  # (T,3,H,W)
        T = x.shape[0]

        # 1) 간단 임베딩: 공간 축소 후 채널 평균 -> (T, g*g)
        x_small = F.adaptive_avg_pool2d(x, (grid, grid))   # (T,3,g,g)
        x_feat = x_small.mean(dim=1).view(T, -1)           # (T, g*g)
        x_feat = F.normalize(x_feat, dim=1)

        # 2) 인접 프레임 코사인 유사도 (T-1)
        sim = (x_feat[1:] * x_feat[:-1]).sum(dim=1)        # (T-1,)
        sim_np = sim.cpu().numpy().tolist()

        print(f"- similarity (len={len(sim_np)}), head:")
        print("  " + ", ".join([f"{i}:{sim_np[i]:.3f}" for i in range(min(32, len(sim_np)))]))
        if len(sim_np) > 32:
            tail = ", ".join([f"{len(sim_np)-32+i}:{sim_np[-32+i]:.3f}" for i in range(32)])
            print("- similarity tail:")
            print("  " + tail)

        # 3) 컷포인트 선택: 유사도 낮은 지점부터, min_len 보장
        K = target_segments
        needed_cuts = max(0, K - 1)
        order = sorted(range(len(sim_np)), key=lambda i: sim_np[i])  # 작은 유사도부터
        cuts = []
        for idx in order:
            cut = idx + 1
            # 최소 길이 제약 (이전/다음 컷과의 거리)
            ok = True
            for c in cuts:
                if abs(cut - c) < min_len:
                    ok = False
                    break
            if not ok:
                continue
            # 양끝 구간도 최소 길이 확보
            left_len = cut - (cuts[-1] if cuts else 0)
            right_len = (T) - cut
            if left_len < min_len or right_len < min_len:
                continue

            cuts.append(cut)
            if len(cuts) >= needed_cuts:
                break

        cuts.sort()
        # 부족하면 균등 분할로 보충
        while len(cuts) < needed_cuts:
            step = T // K
            candidate = (len(cuts) + 1) * step
            if 0 < candidate < T and candidate not in cuts:
                cuts.append(candidate)
            else:
                candidate += 1
                if 0 < candidate < T and candidate not in cuts:
                    cuts.append(candidate)
            cuts.sort()

        bounds = [0] + cuts + [T]
        intervals, keyframes = [], []
        for i in range(len(bounds) - 1):
            s, e = bounds[i], bounds[i + 1]
            intervals.append((s, e))
            keyframes.append((s + e) // 2)

        print(f"- cuts={cuts}")
        print("- intervals [start,end):")
        for s, e in intervals:
            print(f"  {s} → {e}")
        print(f"- keyframes idx: {keyframes}")

        return cuts, intervals, keyframes


    def __getitem__(self, idx):
        if not hasattr(self, "_printed_once"):
            print(f"[INFO] Dataset='{self.__class__.__name__}', subset='{self.subset}', "
                  f"max_frames(final)={self.max_frames}, pre_interval_frames={self.pre_interval_frames}, "
                  f"video_framerate={self.video_framerate}, image_resolution={self.image_resolution}")
            self._printed_once = True

        # if self.mode == 'all':
        #     video_id, caption = self.sentences_dict[idx]
        #     text_ids, text_mask, s, e = self._get_text(caption)
        #
        #     # (1) 먼저 64프레임 확보
        #     vid64, mask64 = self._get_rawvideo_dec(video_id, s, e, force_frames=self.pre_interval_frames)
        #     print(f"[DEBUG][{video_id}] got {vid64.shape[0]} frames for intervaling")
        #
        #     # (2) 유사도 기반 인터벌 → 키프레임 12개
        #     _, _, key_idx = self._intervals_from_frames(
        #         vid64, min_len=4, target_segments=self.final_frames, grid=7
        #     )
        #
        #     # (3) 키프레임만 추출해 최종 12프레임 구성
        #     picked = np.stack([vid64[i] for i in key_idx], axis=0).astype(np.float32)  # (12,3,H,W)
        #     video = picked
        #     video_mask = np.ones(len(key_idx), dtype=np.int64)
        #
        #     print(f"[DEBUG][{video_id}] final picked: {key_idx}, shape={video.shape}, mask sum={int(video_mask.sum())}")
        #     return text_ids, text_mask, video, video_mask, idx, hash(video_id.replace("video", ""))

        if self.mode == 'all':
            video_id, caption = self.sentences_dict[idx]
            text_ids, text_mask, s, e = self._get_text(caption)

            # ✅ 트레일/차분 포함된 최종 12프레임을 바로 얻는다
            video, video_mask = self._get_rawvideo_dec(video_id, s, e)  # force_frames 필요 없음

            return text_ids, text_mask, video, video_mask, idx, hash(video_id.replace("video", ""))

        elif self.mode == 'text':
            video_id, caption = self.sentences_dict[idx]
            text_ids, text_mask, s, e = self._get_text(caption)
            return text_ids, text_mask, idx

        # elif self.mode == 'video':
        #     video_id = self.video_list[idx]
        #     vid64, mask64 = self._get_rawvideo_dec(video_id, force_frames=self.pre_interval_frames)
        #     _, _, key_idx = self._intervals_from_frames(
        #         vid64, min_len=4, target_segments=self.final_frames, grid=7
        #     )
        #     picked = np.stack([vid64[i] for i in key_idx], axis=0).astype(np.float32)
        #     video = picked
        #     video_mask = np.ones(len(key_idx), dtype=np.int64)
        #     print(f"[DEBUG][{video_id}] final picked: {key_idx}, shape={video.shape}, mask sum={int(video_mask.sum())}")
        #     return video, video_mask, idx

        elif self.mode == 'video':
            video_id = self.video_list[idx]
            # ✅ 동일
            video, video_mask = self._get_rawvideo_dec(video_id)

            return video, video_mask, idx


    def get_text_len(self):
        return len(self.sentences_dict)

    def get_video_len(self):
        return len(self.video_list)

    def get_text_content(self, ind):
        return self.sentences_dict[ind][1]

    def get_data_name(self):
        return self.__class__.__name__ + "_" + self.subset

    def get_vis_info(self, idx):
        video_id, caption = self.sentences_dict[idx]
        video_path = self.video_dict[video_id]
        return caption, video_path


def spatial_sampling(
    frames,
    spatial_idx=-1,
    min_scale=256,
    max_scale=320,
    crop_size=224,
    random_horizontal_flip=True,
    inverse_uniform_sampling=False,
    aspect_ratio=None,
    scale=None,
    motion_shift=False,
):
    """
    Perform spatial sampling on the given video frames. If spatial_idx is
    -1, perform random scale, random crop, and random flip on the given
    frames. If spatial_idx is 0, 1, or 2, perform spatial uniform sampling
    with the given spatial_idx.
    Args:
        frames (tensor): frames of images sampled from the video. The
            dimension is `num frames` x `height` x `width` x `channel`.
        spatial_idx (int): if -1, perform random spatial sampling. If 0, 1,
            or 2, perform left, center, right crop if width is larger than
            height, and perform top, center, buttom crop if height is larger
            than width.
        min_scale (int): the minimal size of scaling.
        max_scale (int): the maximal size of scaling.
        crop_size (int): the size of height and width used to crop the
            frames.
        inverse_uniform_sampling (bool): if True, sample uniformly in
            [1 / max_scale, 1 / min_scale] and take a reciprocal to get the
            scale. If False, take a uniform sample from [min_scale,
            max_scale].
        aspect_ratio (list): Aspect ratio range for resizing.
        scale (list): Scale range for resizing.
        motion_shift (bool): Whether to apply motion shift for resizing.
    Returns:
        frames (tensor): spatially sampled frames.
    """
    assert spatial_idx in [-1, 0, 1, 2]
    if spatial_idx == -1:
        if aspect_ratio is None and scale is None:
            frames, _ = video_transforms.random_short_side_scale_jitter(
                images=frames,
                min_size=min_scale,
                max_size=max_scale,
                inverse_uniform_sampling=inverse_uniform_sampling,
            )
            frames, _ = video_transforms.random_crop(frames, crop_size)
        else:
            transform_func = (
                video_transforms.random_resized_crop_with_shift
                if motion_shift
                else video_transforms.random_resized_crop
            )
            frames = transform_func(
                images=frames,
                target_height=crop_size,
                target_width=crop_size,
                scale=scale,
                ratio=aspect_ratio,
            )
        if random_horizontal_flip:
            frames, _ = video_transforms.horizontal_flip(0.5, frames)
    else:
        # The testing is deterministic and no jitter should be performed.
        # min_scale, max_scale, and crop_size are expect to be the same.
        assert len({min_scale, max_scale, crop_size}) == 1
        frames, _ = video_transforms.random_short_side_scale_jitter(
            frames, min_scale, max_scale
        )
        frames, _ = video_transforms.uniform_crop(frames, crop_size, spatial_idx)
    return frames
