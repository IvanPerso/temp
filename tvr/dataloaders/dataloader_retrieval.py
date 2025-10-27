# dataloaders/dataloader_retrieval.py
from __future__ import absolute_import, division, unicode_literals, print_function

import os, json
from os.path import exists
import random
import numpy as np
from torch.utils.data import Dataset

import torch
from PIL import Image
from decord import VideoReader, cpu
from torchvision.transforms import (
    Compose, Resize, CenterCrop, ToTensor, Normalize,
    InterpolationMode, RandomHorizontalFlip, RandomResizedCrop
)
import tvr.dataloaders.video_transforms as video_transforms
from .random_erasing import RandomErasing


def _key_for_cache(video_id, s, e):
    """
    preprocess_clip_intervals.py에서 썼던 키 포맷과 동일하게 만듭니다.
    f"{vid}|{'' if s is None else int(s)}|{'' if e is None else int(e)}"
    """
    ss = "" if (s is None) else str(int(s))
    ee = "" if (e is None) else str(int(e))
    return f"{video_id}|{ss}|{ee}"


class RetrievalDataset(Dataset):
    """General dataset (키프레임 캐시 기반)."""

    _print_counter = 0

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
        self.mode = mode  # all/text/video
        self.config = config

        # 서브클래스가 annotation 로드: (video_id -> path), sentences_dict: idx -> (video_id, (caption, s, e))
        self.video_dict, self.sentences_dict = self._get_anns(self.subset)
        self.video_list = list(self.video_dict.keys())

        print("Video number: {}".format(len(self.video_dict)))
        print("Total Pairs: {}".format(len(self.sentences_dict)))

        # 키프레임 캐시 로드 (subset에 맞춰 다른 파일 사용)
        self.kf_cache = {}
        if self.config is not None:
            kf_path = None
            if self.subset == 'train':
                kf_path = getattr(self.config, 'kf_json_train', None)
            elif self.subset == 'val':
                kf_path = getattr(self.config, 'kf_json_val', None)
            elif self.subset == 'test':
                kf_path = getattr(self.config, 'kf_json_test', None)
            elif self.subset == 'train_test':
                kf_path = getattr(self.config, 'kf_json_train_test', None)

            if kf_path and os.path.isfile(kf_path):
                try:
                    with open(kf_path, 'r', encoding='utf-8') as f:
                        self.kf_cache = json.load(f)
                    print(f"[INFO] Loaded keyframe cache: {kf_path} (items={len(self.kf_cache)})")
                except Exception as ex:
                    print(f"[WARN] Failed to load {kf_path}: {ex}")

        # transforms
        from .rawvideo_util import RawVideoExtractor
        self.rawVideoExtractor = RawVideoExtractor(framerate=video_framerate, size=image_resolution)
        self.transform = Compose([
            Resize(image_resolution, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(image_resolution),
            lambda image: image.convert("RGB"),
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073),
                      (0.26862954, 0.26130258, 0.27577711)),
        ])
        self.tsfm_dict = {
            'clip_test': Compose([
                Resize(image_resolution, interpolation=InterpolationMode.BICUBIC),
                CenterCrop(image_resolution),
                lambda image: image.convert("RGB"),
                ToTensor(),
                Normalize((0.48145466, 0.4578275, 0.40821073),
                          (0.26862954, 0.26130258, 0.27577711)),
            ]),
            'clip_train': Compose([
                RandomResizedCrop(image_resolution, scale=(0.5, 1.0)),
                RandomHorizontalFlip(),
                lambda image: image.convert("RGB"),
                ToTensor(),
                Normalize((0.48145466, 0.4578275, 0.40821073),
                          (0.26862954, 0.26130258, 0.27577711)),
            ])
        }
        self.SPECIAL_TOKEN = {
            "CLS_TOKEN": "<|startoftext|>",
            "SEP_TOKEN": "<|endoftext|>",
            "MASK_TOKEN": "[MASK]",
            "UNK_TOKEN": "[UNK]",
            "PAD_TOKEN": "[PAD]"
        }
        self.image_resolution = image_resolution

        if self.mode in ['all', 'text']:
            self.sample_len = len(self.sentences_dict)
        else:
            self.sample_len = len(self.video_list)

        # (옵션) 학습용 영상 증강 파이프라인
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

    def _get_anns(self, subset='train'):
        raise NotImplementedError

    # ---------- 텍스트 토큰화 ----------
    def _get_text(self, caption):
        if len(caption) == 3:
            _caption_text, s, e = caption
        else:
            raise NotImplementedError

        caption_text = random.choice(_caption_text) if isinstance(_caption_text, list) else _caption_text
        words = self.tokenizer.tokenize(caption_text)

        words = [self.SPECIAL_TOKEN["CLS_TOKEN"]] + words
        total_length_with_CLS = self.max_words - 1
        if len(words) > total_length_with_CLS:
            words = words[:total_length_with_CLS]
        words = words + [self.SPECIAL_TOKEN["SEP_TOKEN"]]

        input_ids = self.tokenizer.convert_tokens_to_ids(words)
        input_mask = [1] * len(input_ids)

        while len(input_ids) < self.max_words:
            input_ids.append(0)
            input_mask.append(0)

        input_ids = np.array(input_ids)
        input_mask = np.array(input_mask)
        return input_ids, input_mask, s, e

    # ---------- 폴백: 균등 샘플 ----------
    def _get_rawvideo_dec_uniform(self, video_path, s=None, e=None):
        video_mask = np.zeros(self.max_frames, dtype=np.int64)
        video = np.zeros((self.max_frames, 3, self.image_resolution, self.image_resolution), dtype=np.float32)

        if not exists(video_path):
            raise FileNotFoundError(video_path)

        vreader = VideoReader(video_path, ctx=cpu(0))
        fps = float(vreader.get_avg_fps())
        f_start = 0 if s is None else int(max(0, int(s) * fps))
        f_end = int(min((len(vreader) - 1) if e is None else int(max(0, int(e) * fps)), len(vreader) - 1))
        if f_start > f_end:
            f_start, f_end = f_end, f_start

        num_frames = f_end - f_start + 1
        if num_frames <= 0:
            return video, video_mask

        sample_pos = list(np.linspace(f_start, f_end, num=self.max_frames, dtype=int))
        frames = [Image.fromarray(f) for f in vreader.get_batch(sample_pos).asnumpy()]
        if self.subset == "train":
            frames = self.aug_transform(frames)

        patch = torch.stack([self.transform(img) for img in frames])
        L = patch.shape[0]
        video[:L, ...] = patch.numpy()
        video_mask[:L] = 1
        return video, video_mask

    # ---------- 키프레임 캐시 사용 ----------
    def _get_rawvideo_dec_from_kf(self, video_id, s=None, e=None):
        """
        keyframe json의 picked_indices(절대 프레임 인덱스)를 사용해 self.max_frames 장을 로드합니다.
        """
        # 1) 엔트리 찾기
        key = _key_for_cache(video_id, s, e)
        entry = self.kf_cache.get(key, None)
        if entry is None:
            # (fallback) s,e 없이 저장된 경우가 많으므로 video_id만 일치하는 엔트리 탐색
            for k, v in self.kf_cache.items():
                if v.get("video_id", "") == video_id:
                    entry = v
                    break

        # 캐시 없으면 균등샘플 폴백
        if entry is None:
            return self._get_rawvideo_dec_uniform(self.video_dict[video_id], s, e)

        # 비디오 경로
        vpath = entry.get("video_path", self.video_dict.get(video_id, None))
        if not vpath:
            vpath = self.video_dict[video_id]
        if not exists(vpath):
            vpath = self.video_dict[video_id]

        picked = entry.get("picked_indices", [])
        if len(picked) == 0:
            return self._get_rawvideo_dec_uniform(vpath, s, e)

        # max_frames에 맞추기 (과하면 다운샘플, 적으면 업샘플/중복)
        if len(picked) != self.max_frames:
            picked = [picked[i] for i in np.linspace(0, len(picked) - 1, num=self.max_frames, dtype=int)]

        # 2) 프레임 로드
        vreader = VideoReader(vpath, ctx=cpu(0))
        picked_adj = [min(max(0, int(p)), len(vreader) - 1) for p in picked]
        frames = [Image.fromarray(f) for f in vreader.get_batch(picked_adj).asnumpy()]
        if self.subset == "train":
            frames = self.aug_transform(frames)

        video = torch.stack([self.transform(img) for img in frames]).numpy().astype(np.float32)
        video_mask = np.ones(self.max_frames, dtype=np.int64)
        return video, video_mask

    # ---------- 샘플 반환 ----------
    def __getitem__(self, idx):
        if self.mode == 'all':
            video_id, caption = self.sentences_dict[idx]
            text_ids, text_mask, s, e = self._get_text(caption)

            # 키프레임 캐시 우선 → 실패 시 균등 샘플
            try:
                video, video_mask = self._get_rawvideo_dec_from_kf(video_id, s, e)
            except Exception as ex:
                print(f"[WARN] KF decode failed for {video_id}: {ex}")
                video, video_mask = self._get_rawvideo_dec_uniform(self.video_dict[video_id], s, e)

            return text_ids, text_mask, video, video_mask, idx, hash(video_id.replace("video", ""))

        elif self.mode == 'text':
            video_id, caption = self.sentences_dict[idx]
            text_ids, text_mask, s, e = self._get_text(caption)
            return text_ids, text_mask, idx

        elif self.mode == 'video':
            video_id = self.video_list[idx]
            try:
                video, video_mask = self._get_rawvideo_dec_from_kf(video_id, None, None)
            except Exception as ex:
                print(f"[WARN] KF decode failed for {video_id}: {ex}")
                video, video_mask = self._get_rawvideo_dec_uniform(self.video_dict[video_id], None, None)
            return video, video_mask, idx

    # ---------- 메타 ----------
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