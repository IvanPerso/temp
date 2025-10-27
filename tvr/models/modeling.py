from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import logging
from collections import OrderedDict
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn.utils.rnn import pad_packed_sequence, pack_padded_sequence
import torch.nn.functional as F
from .module_clip import CLIP, convert_weights, _PT_NAME
from .module_cross import Transformer as TransformerClip
from .module_tome_patch import apply_patch as tome_patch
from .module_tome_utils import parse_r
from .until_module import LayerNorm, AllGather, AllGather2, CrossEn, MSE, ArcCrossEn, KL
from .module_tome_merge import _CoProj
import numpy as np
import copy
allgather = AllGather.apply
allgather2 = AllGather2.apply

logger = logging.getLogger(__name__)

class ResidualLinear(nn.Module):
    def __init__(self, d_int: int):
        super(ResidualLinear, self).__init__()

        self.fc_relu = nn.Sequential(nn.Linear(d_int, d_int),
                                     nn.ReLU(inplace=True))

    def forward(self, x):
        x = x + self.fc_relu(x)
        return x
    
class TemporalAttention1D(nn.Module):
    """
    (B, F, D) → (B, D)
    - 학습 가능한 query로 frame-level 중요도 α_t를 산출해 가중 요약
    - mask: (B, F), 1=유효, 0=패딩. softmax 전에 -inf 마스킹
    - 반환: pooled (B, D), attn_weights (B, F)
    """
    def __init__(self, dim: int, heads: int = 1, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.dim = dim
        # 간단·가벼운 구조: learnable query + 선형 K,V
        self.query = nn.Parameter(torch.randn(heads, dim))          # (H, D)
        self.key   = nn.Linear(dim, dim, bias=False)                # (D→D)
        self.value = nn.Linear(dim, dim, bias=False)
        self.drop  = nn.Dropout(dropout)

        nn.init.normal_(self.query, std=0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        """
        x:    (B, F, D)
        mask: (B, F) with {0,1}, optional
        return: pooled (B, D), weights (B, F)
        """
        B, F, D = x.shape
        assert D == self.dim, f"TemporalAttention1D: D mismatch: {D} != {self.dim}"

        # K,V 생성
        K = self.key(x)   # (B, F, D)
        V = self.value(x) # (B, F, D)

        # H개의 쿼리로 프레임 중요도 산출
        # 점수: (B, H, F) = (H, D) · (B, F, D)^T
        # einsum 'hd,bfd->bhf' : h×d · b×f×d -> b×h×f
        scores = torch.einsum('hd,bfd->bhf', self.query, K)

        if mask is not None:
            # mask=0인 위치는 -inf로 가려서 softmax 가중치 0이 되게 함
            mask = mask.unsqueeze(1)  # (B,1,F)
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # softmax로 가중치
        attn = torch.softmax(scores, dim=-1)   # (B, H, F)
        attn = self.drop(attn)

        # 가중합: (B, H, D)
        # 'bhf,bfd->bhd' : b×h×f · b×f×d -> b×h×d
        out = torch.einsum('bhf,bfd->bhd', attn, V)

        # 헤드 평균으로 (B, D)
        out = out.mean(dim=1)  # (B, D)

        # 다 쿼리의 평균 가중치를 리턴 (해석/디버그용)
        weights = attn.mean(dim=1)  # (B, F)
        return out, weights



class VTRModel(nn.Module):
    def __init__(self, config):
        super(VTRModel, self).__init__()
        
        self.config = config
        backbone = getattr(config, 'base_encoder', "ViT-B/32")

        self.lora_dim = config.lora_dim
        logger.info("v_LoRA: {} dim".format(self.lora_dim))
        
        assert backbone in _PT_NAME
        model_path = os.path.join(config.pretrained_path, _PT_NAME[backbone])
        if os.path.exists(model_path):
            FileNotFoundError
        try:
            # loading JIT archive
            model = torch.jit.load(model_path, map_location="cpu").eval()
            state_dict = model.state_dict()
        except RuntimeError:
            state_dict = torch.load(model_path, map_location="cpu")

        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len(
            [k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])
        #visual.로 시작하고 .attn.in_proj_weight로 끝나는 키의 개수를 세면 그것이 바로 비전 모델에 쌓인 트랜스포머 블록의 총개수
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size

        embed_dim = state_dict["text_projection"].shape[1]
        context_length = state_dict["positional_embedding"].shape[0]
        vocab_size = state_dict["token_embedding.weight"].shape[0]
        transformer_width = state_dict["ln_final.weight"].shape[0]
        transformer_heads = transformer_width // 64
        transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith(f"transformer.resblocks")))

        self.merge_layer = [int(_l) for _l in config.merge_layer.split('-')]
        self.merge_frame_num = [int(_l) for _l in config.merge_frame_num.split('-')]
        frame_num_list=[]
        frame_num = config.max_frames
        for _l in range(len(self.merge_layer)):
            frame_num_list.append(frame_num)
            frame_num = frame_num // self.merge_frame_num[_l]
        logger.info('Position_embedding: {}'.format(frame_num_list))
        
        self.clip = CLIP(embed_dim, image_resolution, vision_layers, vision_width, vision_patch_size,
                         context_length, vocab_size, transformer_width, transformer_heads, transformer_layers, self.lora_dim, 
                        self.merge_layer, config.frame_pos, frame_num_list)
        
        # --- Temporal Attention 설정 ---
        self.use_temporal_attn = bool(getattr(config, "use_temporal_attn", True))
        if self.use_temporal_attn:
            self.temporal_attn = TemporalAttention1D(dim=embed_dim, heads=1, dropout=0.0)
            logger.info("TemporalAttention1D: enabled (dim=%d, heads=1)", embed_dim)
        else:
            self.temporal_attn = None
            logger.info("TemporalAttention1D: disabled (mean pooling)")

        self.loss_fct = CrossEn(config)

        self.clip.load_state_dict(state_dict, strict=False)

        self.tome_r = config.tome_r
        self.tome_tracesource = config.tome_tracesource
        self.tome_propattn = config.tome_propattn
        logger.info("tome: {} r | {} tracesource | {} propattn".format(self.tome_r, self.tome_tracesource, self.tome_propattn))
        
        logger.info("merge_layer: {}".format(config.merge_layer))
        logger.info("merge_frame_num: {}".format(config.merge_frame_num))
        logger.info("merge_token_proportion: {}".format(config.merge_token_proportion))
        logger.info("frame_pos: {}".format(config.frame_pos))

        self.merge_token_proportion = [int(_l) / 100 for _l in config.merge_token_proportion.split('-')]
        self.frame_pos = config.frame_pos
        
        self.merge_layer = [int(_l) for _l in config.merge_layer.split('-')]
        self.merge_frame_num = [int(_l) for _l in config.merge_frame_num.split('-')]
        self.TVPt_Video_Positional_embedding = []
        if config.base_encoder == "ViT-B/32":
            patch_num = 50
        else:
            patch_num = 197
        cls_num = 1
        frame_num = config.max_frames
        self.patch_list = [patch_num]
        self.frame_list = [frame_num]
        for _l in range(12):
            if _l not in self.merge_layer:
                if _l < self.merge_layer[0]:
                    patch_num = patch_num - self.tome_r
                    self.patch_list.append(patch_num)
                    self.frame_list.append(frame_num)
                else:
                    patch_num = patch_num - int(patch_num * self.merge_token_proportion[1])
                    self.patch_list.append(patch_num)
                    self.frame_list.append(frame_num)
            else:
                M_frame_num = self.merge_frame_num.pop(0)
                M_token_num = int(patch_num * M_frame_num * self.merge_token_proportion[0])

                assert frame_num % M_frame_num == 0
                patch_num = patch_num * M_frame_num - M_token_num
                cls_num = cls_num * M_frame_num
                frame_num = frame_num // M_frame_num
                self.patch_list.append(patch_num)
                self.frame_list.append(frame_num)

                patch_num = patch_num - int(patch_num * self.merge_token_proportion[1])
                self.patch_list.append(patch_num)
                self.frame_list.append(frame_num)
        
        self.merge_layer = [int(_l) for _l in config.merge_layer.split('-')]
        self.merge_frame_num = [int(_l) for _l in config.merge_frame_num.split('-')]
            
        tome_patch(self.clip, trace_source=self.tome_tracesource, prop_attn=self.tome_propattn)

        self.clip.co_attn_proj = _CoProj(vision_width)
        self.clip._tome_info["co_attn_proj"] = self.clip.co_attn_proj

        self.merge_mode = getattr(config, "merge_mode", "wavg")   # "wavg"(기본) or "attn"
        self.merge_tau  = float(getattr(config, "merge_tau", 0.07))
        self.clip._tome_info["merge_mode"] = self.merge_mode
        self.clip._tome_info["merge_tau"]  = self.merge_tau
        self.clip._tome_info["merge_tau_mix"]= (getattr(config, "merge_tau_mix", None))  # None이면 내부에서 tau 재사용
        self.clip._tome_info["merge_k"]      = int(getattr(config, "merge_k", 5))

        
    def forward(self, text_ids, text_mask, video, video_mask=None, idx=None, global_step=0):
        text_ids = text_ids.view(-1, text_ids.shape[-1])
        text_mask = text_mask.view(-1, text_mask.shape[-1])
        video_mask = video_mask.view(-1, video_mask.shape[-1])
        video = torch.as_tensor(video).float()
        if len(video.size()) == 5:
            b, n_v, d, h, w = video.shape
            video = video.view(b * n_v, d, h, w)
        else:
            b, pair, bs, ts, channel, h, w = video.shape
            video = video.view(b * pair * bs * ts, channel, h, w)

        cls = self.get_text_feat(text_ids, text_mask)
        video_feat = self.get_video_feat(video, video_mask)
        
        cls = allgather(cls, self.config)
        video_feat = allgather(video_feat, self.config)
        torch.distributed.barrier()
        
        logit_scale = self.clip.logit_scale.exp()
        loss = 0.
        
        t_feat = cls / cls.norm(dim=-1, keepdim=True)
        v_feat = video_feat / video_feat.norm(dim=-1, keepdim=True)

        t2v_logits = torch.einsum('td,vd->tv', [t_feat, v_feat])

        loss_t2v = self.loss_fct(t2v_logits * logit_scale)
        loss_v2t = self.loss_fct(t2v_logits.T * logit_scale)
        loss = (loss_t2v + loss_v2t) / 2
        
        return loss

    def stage1_eval(self, text_ids, text_mask, video, video_mask=None, idx=None, global_step=0):
        text_ids = text_ids.view(-1, text_ids.shape[-1])
        text_mask = text_mask.view(-1, text_mask.shape[-1])
        video_mask = video_mask.view(-1, video_mask.shape[-1])
        video = torch.as_tensor(video).float()
        if len(video.size()) == 5:
            b, n_v, d, h, w = video.shape
            video = video.view(b * n_v, d, h, w)
        else:
            b, pair, bs, ts, channel, h, w = video.shape
            video = video.view(b * pair * bs * ts, channel, h, w)

        cls = self.get_text_feat(text_ids, text_mask)
        video = self.get_video_feat(video, video_mask)

        return cls, video

    def stage2_eval(self, cls, text_mask, video_feat, video_mask):
        logit_scale = self.clip.logit_scale.exp()
        
        t_feat = cls / cls.norm(dim=-1, keepdim=True) 
        v_feat = video_feat / video_feat.norm(dim=-1, keepdim=True) 

        t2v_logits = torch.einsum('td,vd->tv', [t_feat, v_feat])
        
        return t2v_logits * logit_scale

    def get_text_feat(self, text_ids, orig_mask):
        b = text_ids.size(0)
        x = self.clip.token_embedding(text_ids) 
        max_t_len = x.size(1)
        pos_emd = self.clip.positional_embedding[:max_t_len, :]
        x = x + pos_emd

        mask = orig_mask
        text_length = max_t_len
        attn_mask = self.clip.build_attention_mask(text_length).repeat(x.size(0), 1, 1).to(mask.device)
        inf = torch.zeros((text_length, text_length)).fill_(float("-inf")).repeat(x.size(0), 1, 1).to(mask.device)
        mask = mask.unsqueeze(1).expand(-1, mask.size(1), -1)
        attn_mask = torch.where(mask>0, attn_mask, inf)
    
        x = self.clip.transformer(x, attn_mask)

        hidden = self.clip.ln_final(x) @ self.clip.text_projection
        cls = hidden[torch.arange(hidden.shape[0]), text_ids.argmax(dim=-1)]

        cls = cls.float()
        cls = cls.view(b, -1, cls.size(-1)).squeeze(1)
        return cls

    def get_video_feat(self, video, video_mask):
        # ToMe bookkeeping 초기화
        self.clip._tome_info["size"] = None
        self.clip._tome_info["source"] = None
        self.clip._tome_info["cls_num"] = 1
        self.clip._tome_info["frame_num"] = self.frame_list[0]
        self.clip._tome_info["token_num"] = self.patch_list[0]

        # 레이어별 frame-merge 계획
        self.merge_frame_num = [int(_l) for _l in self.config.merge_frame_num.split('-')]

        b, n_f = video_mask.size()
        org_n_f = n_f  # 원래 프레임 수(마스크 길이)
        x = video

        # --- CLIP 비전 인코더 stem ---
        x = self.clip.visual.conv1(x)                          # (B*T, C, H', W')
        print("[modeling.py]의 VTRModel.get_video_feat -> VIDEO after conv1 (B*Nf, D, gh, gw):", x.shape) 
        x = x.reshape(x.shape[0], x.shape[1], -1)              # (B*T, C, L)
        x = x.permute(0, 2, 1)                                 # (B*T, L, C)
        x = torch.cat(
            [
                self.clip.visual.class_embedding.to(x.dtype)
                + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
                x,
            ],
            dim=1,
        )                                                       # (B*T, 1+L, C)

        print("[modeling.py]의 VTRModel.get_video_feat -> VIDEO patch+cls (B*Nf, 1+T, D):", x.shape)
        x = x + self.clip.visual.positional_embedding.to(x.dtype)
        x = self.clip.visual.ln_pre(x)
        _, token_T, d_v = x.size()

        
        # --- Transformer + ToMe ---
        for res_i, res_block in enumerate(self.clip.visual.transformer.resblocks):
            print("\nLayer for Token Merge start\n","*"*50)
            print(f"[L{res_i}] BEFORE block  x:", x.shape,
                    " | frames:", self.clip._tome_info["frame_num"],
                    " tokens:", self.clip._tome_info["token_num"],
                    " cls:", self.clip._tome_info["cls_num"])
            if res_i not in self.merge_layer:
                if res_i < self.merge_layer[0]:
                    x = res_block(x, M_frame_num=1, M_token_num=[self.tome_r])
                else:
                    M_token_num = int(self.clip._tome_info["token_num"] * self.merge_token_proportion[1])
                    M_token_num = min(
                        (self.clip._tome_info["token_num"] - self.clip._tome_info["cls_num"]) // 2,
                        M_token_num,
                    )
                    x = res_block(x, M_frame_num=1, M_token_num=[M_token_num])
            else:
                print(f"frame merge 시작")
                M_frame_num = self.merge_frame_num.pop(0)
                print(f"M_frame_num: {M_frame_num}, self.merge_token_proportion[0]: {self.merge_token_proportion[0]}, self.merge_token_proportion[1]: {self.merge_token_proportion[1]}")
                M_token_num_0 = int(self.clip._tome_info["token_num"] * M_frame_num * self.merge_token_proportion[0])
                M_token_num_0 = min(
                    (self.clip._tome_info["token_num"] - self.clip._tome_info["cls_num"]) * M_frame_num // 2,
                    M_token_num_0,
                )
                M_token_num_1 = int(
                    (self.clip._tome_info["token_num"] * M_frame_num - M_token_num_0) * self.merge_token_proportion[1]
                )
                M_token_num_1 = min(
                    ((self.clip._tome_info["token_num"] - self.clip._tome_info["cls_num"]) * M_frame_num - M_token_num_0) // 2,
                    M_token_num_1,
                )
                x = res_block(
                    x,
                    M_frame_num=M_frame_num,
                    M_token_num=[M_token_num_0, M_token_num_1],
                    frame_pos=self.frame_pos,
                )
                
                
            print(f"[L{res_i}] AFTER  block  x:", x.shape,
                " | frames:", self.clip._tome_info["frame_num"],
                " tokens:", self.clip._tome_info["token_num"],
                " cls:", self.clip._tome_info["cls_num"])
            print("Layer for Token Merge end\n","*"*50)
        
        n_f     = int(self.clip._tome_info["frame_num"])   # 최종 프레임 수 (L10에서 1이 됨)
        token_T = int(self.clip._tome_info["token_num"])   # 최종 토큰 수
        cls_num = int(self.clip._tome_info["cls_num"])     # 최종 CLS 토큰 수 (2→4→12처럼 커짐)
        T_actual = x.size(1)
        print("VIDEO end-of-transformer  (B*Nf', T', D):", x.shape,
            " | frames:", n_f, " tokens:", token_T, " T_actual:", T_actual, " cls:", cls_num)
        # x: (B*n_f, T, Dv)  -> (B, n_f, T, Dv)
        x = x.view(b, n_f, token_T, d_v)

        
        x = x[:, :, :cls_num, :].reshape(b, org_n_f, d_v)
        hidden = self.clip.visual.ln_post(x) @ self.clip.visual.proj
        video_feat = hidden.float().contiguous()
        video_feat = video_feat / (video_feat.norm(dim=-1, keepdim=True) + 1e-6)
        print("VIDEO before avg-pool  (B, Nf_org, D):", video_feat.shape, " | mask:", video_mask.shape)
        video_feat = self.get_video_avg_feat(video_feat, video_mask)  # (B, D)
        print("VIDEO feat after avg-pool (B, D):", video_feat.shape)
        return video_feat

    def get_video_avg_feat(self, video_feat, video_mask):
        """
        video_feat: (B, F, D) 또는 (B*F, D)  — 여기서는 (B, F, D)로 변환 후 사용
        video_mask: (B, F) with {0,1}
        return: (B, D)
        """
        # 0) B, F 확보
        if video_mask.dim() != 2:
            raise RuntimeError(f"[get_video_avg_feat] video_mask must be (B,F), got {tuple(video_mask.shape)}")
        B, F = video_mask.shape

        # 1) video_feat을 (B,F,D)로 복원/검증
        if video_feat.dim() == 2:
            BF, D = video_feat.shape
            if BF != B * F:
                raise RuntimeError(
                    f"[get_video_avg_feat] Flattened video_feat has wrong first dim: "
                    f"got {BF}, expected B*F={B*F}. video_feat.shape={tuple(video_feat.shape)}, "
                    f"video_mask.shape={tuple(video_mask.shape)}"
                )
            video_feat = video_feat.view(B, F, D)
        elif video_feat.dim() == 3:
            if video_feat.shape[0] != B or video_feat.shape[1] != F:
                raise RuntimeError(
                    f"[get_video_avg_feat] video_feat must be (B,F,D). "
                    f"Got {tuple(video_feat.shape)} while mask is {tuple(video_mask.shape)}"
                )
            D = video_feat.shape[-1]
        else:
            raise RuntimeError(f"[get_video_avg_feat] video_feat must be 2D or 3D, got {video_feat.dim()}D")

        # 2) 마스크 전처리
        # (B,F,1)로 브로드캐스트하기 위한 float 버전
        mask_float = video_mask.to(dtype=video_feat.dtype).unsqueeze(-1)  # (B,F,1)

        # 3) Temporal Attention 경로 (권장)
        if self.use_temporal_attn and (self.temporal_attn is not None):
            print(f"[get_video_avg_feat] USE temporal_attn")
            # 엣지 케이스: 어떤 배치 항목은 프레임이 전부 0일 수 있음 → 안전 폴백
            valid_counts = video_mask.sum(dim=1)  # (B,)
            has_valid = (valid_counts > 0)

            out = torch.zeros(B, D, dtype=video_feat.dtype, device=video_feat.device)

            if has_valid.any():
                # 유효한 샘플만 attention 적용
                vid_valid   = video_feat[has_valid]          # (~B, F, D)
                mask_valid  = video_mask[has_valid]          # (~B, F)
                pooled, weights = self.temporal_attn(vid_valid, mask=mask_valid)  # (~B, D), (~B, F)
                out[has_valid] = pooled

            if (~has_valid).any():
                # 전부 0인 샘플은 mean-pool 폴백 (기존 로직과 동일)
                vid_zero = video_feat[~has_valid]            # (~B, F, D)
                # 평균 시 마스크합 0 → 1로 가드
                mask_zero = mask_float[~has_valid]           # (~B, F, 1)
                denom = mask_zero.sum(dim=1).clamp_min(1.0)  # (~B, 1)
                mean_pool = (vid_zero * mask_zero).sum(dim=1) / denom
                out[~has_valid] = mean_pool

            return out  # (B, D)

        # 4) (옵션) mean-pool 경로 (Temporal Attention 비활성화 시)
        print(f"[get_video_avg_feat] DO NOT USE temporal_attn")
        video_feat = video_feat * mask_float                           # (B,F,D)
        denom = mask_float.sum(dim=1).clamp_min(1.0)                   # (B,1)
        video_feat = video_feat.sum(dim=1) / denom                     # (B,D)
        return video_feat

    # def get_video_avg_feat(self, video_feat, video_mask):
    #     """
    #     video_feat: (B, F, D) 또는 (B*F, D)
    #     video_mask: (B, F)
    #     return: (B, D)
    #     """
    #     # 0) B, F 확보
    #     if video_mask.dim() != 2:
    #         raise RuntimeError(f"[get_video_avg_feat] video_mask must be (B,F), got {tuple(video_mask.shape)}")
    #     B, F = video_mask.shape

    #     # 1) video_feat을 (B,F,D)로 복원/검증
    #     if video_feat.dim() == 2:
    #         # (B*F, D)인 경우
    #         BF, D = video_feat.shape
    #         if BF != B * F:
    #             raise RuntimeError(
    #                 f"[get_video_avg_feat] Flattened video_feat has wrong first dim: "
    #                 f"got {BF}, expected B*F={B*F}. video_feat.shape={tuple(video_feat.shape)}, "
    #                 f"video_mask.shape={tuple(video_mask.shape)}"
    #             )
    #         video_feat = video_feat.view(B, F, D)
    #     elif video_feat.dim() == 3:
    #         if video_feat.shape[0] != B or video_feat.shape[1] != F:
    #             raise RuntimeError(
    #                 f"[get_video_avg_feat] video_feat must be (B,F,D). "
    #                 f"Got {tuple(video_feat.shape)} while mask is {tuple(video_mask.shape)}"
    #             )
    #     else:
    #         raise RuntimeError(f"[get_video_avg_feat] video_feat must be 2D or 3D, got {video_feat.dim()}D")

    #     # 2) 원래 평균 로직 (그대로)
    #     video_mask_un = video_mask.to(dtype=torch.float).unsqueeze(-1)     # (B,F,1)
    #     video_feat = video_feat * video_mask_un                             # (B,F,D)
    #     video_mask_un_sum = torch.sum(video_mask_un, dim=1, dtype=torch.float)  # (B,1)
    #     video_mask_un_sum[video_mask_un_sum == 0.] = 1.
    #     video_feat = torch.sum(video_feat, dim=1) / video_mask_un_sum       # (B,D)
    #     return video_feat



    @property
    def dtype(self):
        """
        :obj:`torch.dtype`: The dtype of the module (assuming that all the module parameters have the same dtype).
        """
        try:
            return next(self.parameters()).dtype
        except StopIteration:
            def find_tensor_attributes(module: nn.Module):
                tuples = [(k, v) for k, v in module.__dict__.items() if torch.is_tensor(v)]
                return tuples

            gen = self._named_members(get_members_fn=find_tensor_attributes)
            first_tuple = next(gen)
            return first_tuple[1].dtype

    def init_weights(self, module):
        """ Initialize the weights.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, LayerNorm):
            if 'beta' in dir(module) and 'gamma' in dir(module):
                module.beta.data.zero_()
                module.gamma.data.fill_(1.0)
            else:
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
