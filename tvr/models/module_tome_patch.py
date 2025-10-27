# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# --------------------------------------------------------

from typing import Tuple, List, Optional

import torch
import torch.nn.functional as F
from .module_clip import Attention, ResidualAttentionBlock, CLIP
from .module_tome_merge import (
    bipartite_soft_matching,
    merge_wavg,
    merge_cos_coattn_pairwise
)
import logging

logger = logging.getLogger(__name__)

# ---------- 유틸: r 캡핑/스킵 가드 ----------
def _cap_r_and_check(token_num: int, cls_num: int, r: int) -> int:
    """
    패치 수가 부족하면 0으로 만들어 merge를 스킵.
    그렇지 않으면 r을 (n_patch // 2)로 캡핑.
    """
    n_patch = token_num - cls_num
    if r <= 0 or n_patch < 2:
        return 0
    return min(int(r), int(n_patch // 2))

def _ensure_size_tensor(x: torch.Tensor, size: torch.Tensor | None) -> torch.Tensor:
    """size(logit 보정용) 텐서를 x와 동일한 B,T 모양의 ones로 안전 초기화."""
    if size is None:
        return torch.ones_like(x[..., 0:1])  # (B,T,1)
    return size


class ToMeBlock(ResidualAttentionBlock):
    """
    원본 흐름 유지:
      - pre-attn: x(ln_1전) 기반 surrogate metric 사용
      - post-attn: ToMeAttention이 반환하는 metric(K 평균)
      - merge_wavg / merge_wattn 선택 가능
      - r·n_patch 가드로 빈 축 방지
    """

    def forward(
        self,
        x: torch.Tensor,
        M_frame_num: int = 1,
        M_token_num: List[int] = [2],
        frame_pos: int = 0
    ) -> torch.Tensor:

        dbg = bool(self._tome_info.get("debug", False))

        if dbg:
            print(f"[ToMeBlock] ENTER  x={tuple(x.shape)}  "
                  f"frames={self._tome_info['frame_num']}  tokens={self._tome_info['token_num']}  "
                  f"cls={self._tome_info['cls_num']}  M_frame_num={M_frame_num}  M_token_num={M_token_num}")
        prev_T = x.size(1)
        prev_frames = int(self._tome_info["frame_num"])
        prev_cls = int(self._tome_info["cls_num"])
        r_pre_eff = 0
        r_post_eff = 0

        # ------ pre-attn merge (frame 병합) ------
        r_f = int(M_frame_num)
        if r_f > 1:
            r_pre = int(M_token_num[0])
            bsz, token_num, embed_dim = x.shape
            cls_num = self._tome_info["cls_num"]
            pos_cat = None
            if dbg:
                print(f"[ToMeBlock/pre] TRY frame-merge: r_f={r_f}, "
                      f"before x={tuple(x.shape)}  cls={self._tome_info['cls_num']} tokens={self._tome_info['token_num']}")


            # size 보정 텐서 안전 초기화
            self._tome_info["size"] = _ensure_size_tensor(x, self._tome_info.get("size", None))

            # x, metric, size 를 (B//r_f, r_f, T, C)로 리쉐이프 후 cls/patch 결합
            x_ = x.reshape(bsz // r_f, r_f, token_num, embed_dim)
            size_ = self._tome_info["size"].reshape(bsz // r_f, r_f, token_num, 1)

            # --- pre-attn metric (surrogate): ln_1 통과 전후로 큰 차이 없음. detach+정규화로 사용
            metric_ = x.detach().reshape(bsz // r_f, r_f, token_num, embed_dim)
            metric_ = F.normalize(metric_, dim=-1, eps=1e-6)

            # cls/patch 전개
            x_cls = x_[:, :, :cls_num, :].reshape(bsz // r_f, -1, embed_dim)
            x_patch = x_[:, :, cls_num:, :].reshape(bsz // r_f, -1, embed_dim)
            x_cat = torch.cat([x_cls, x_patch], dim=1)  # (B//r_f, r_f*cls + r_f*patch, C)

            metric_cls = metric_[:, :, :cls_num, :].reshape(bsz // r_f, -1, embed_dim)
            metric_patch = metric_[:, :, cls_num:, :].reshape(bsz // r_f, -1, embed_dim)
            metric_cat = torch.cat([metric_cls, metric_patch], dim=1)

            size_cls = size_[:, :, :cls_num, :].reshape(bsz // r_f, -1, 1)
            size_patch = size_[:, :, cls_num:, :].reshape(bsz // r_f, -1, 1)
            size_cat = torch.cat([size_cls, size_patch], dim=1)

            # (옵션) 프레임 포지션 임베딩
            if frame_pos == 1:
                # TVPt_Video_Positional_embedding: (1, T_frame, 1, embed_dim)처럼 가정
                try:
                    Position_Embed = self.TVPt_Video_Positional_embedding.reshape(
                        1,
                        prev_frames // r_f,
                        r_f,
                        1,
                        embed_dim,
                    )
                    Position_Embed = Position_Embed.expand(
                        bsz // prev_frames, -1, -1, token_num, -1
                    ).reshape(bsz // r_f, r_f, token_num, embed_dim)

                    pos_cls = Position_Embed[:, :, :cls_num, :].reshape(bsz // r_f, -1, embed_dim)
                    pos_patch = Position_Embed[:, :, cls_num:, :].reshape(bsz // r_f, -1, embed_dim)
                    pos_cat = torch.cat([pos_cls, pos_patch], dim=1)
                except Exception as e:
                        if dbg:
                            print(f"[ToMeBlock] skip frame_pos due to shape: {e}")
                        pos_cat = None


            # --- metric_cat 구성 (이제 pos_cat이 준비된 상태)
            metric_cls = metric_[:, :, :cls_num, :].reshape(bsz // r_f, -1, embed_dim)
            metric_patch = metric_[:, :, cls_num:, :].reshape(bsz // r_f, -1, embed_dim)
            metric_cat = torch.cat([metric_cls, metric_patch], dim=1)

            # ★ NEW: 위치 바이어스를 'metric'에만 반영
            pos_bias_alpha = float(self._tome_info.get("pos_bias_alpha", 0.1))
            if (frame_pos == 1) and (pos_cat is not None) and (pos_bias_alpha > 0.0):
                metric_cat = F.normalize(
                    metric_cat + pos_bias_alpha * F.normalize(pos_cat, dim=-1, eps=1e-6),
                    dim=-1, eps=1e-6
                )
                
            # ToMe bookkeeping 업데이트(merge 전에 현재 토큰 수로 캡핑/체크)
            token_num_cat = x_cat.size(1)  # r_f*cls + r_f*patch
            r_pre_eff = _cap_r_and_check(token_num_cat, cls_num * r_f, r_pre)
            self._tome_info["frame_num"] = prev_frames // r_f

            if r_pre_eff > 0:
                #cls temporal attn 을 위한 코드수정
                # if pos_cat is not None:
                #     x_cat = x_cat + pos_cat

                

                # merge 방식 분기

                if self._tome_info.get("merge_mode", "wavg") == "cos_coattn":
                    print("merge_cos_coattn_pairwise()  [pre]")
                    co_attn_proj = self._tome_info["co_attn_proj"]
                    x_cat, size_cat = merge_cos_coattn_pairwise(
                        metric=metric_cat,
                        x=x_cat,
                        cls_num=cls_num * r_f,
                        r=r_pre_eff,
                        co_attn_proj=co_attn_proj,
                        size=size_cat,
                        tag="cos_coattn_pair-pre",
                    )

                # if self._tome_info.get("merge_mode", "wavg") == "cos_coattn":
                #     tau = float(self._tome_info.get("merge_tau", 0.07))
                #     k = int(self._tome_info.get("merge_k", 3))
                #     co_attn_proj = self._tome_info["co_attn_proj"] # 모델에서 전달받은 모듈
                    
                #     x_ln = self.ln_1(x)  # ★ D차원 입력
                #     x, self._tome_info["size"] = merge_cos_then_coattn(
                #         metric=metric_post, x=x, cls_num=cls_now,
                #         metric=metric_post, x=x, x_for_proj=x_ln, cls_num=cls_now,
                #         r=r_post_eff, k=k, tau=tau,
                #         co_attn_proj=co_attn_proj,
                #         size=self._tome_info["size"], tag="cos_coattn-pre",
                #     )
                # elif self._tome_info.get("merge_mode", "wavg") == "attn_softk":
                #     tau_pair = float(self._tome_info.get("merge_tau", 0.07))
                #     tau_mix_cfg = self._tome_info.get("merge_tau_mix", None)
                #     tau_mix = float(tau_mix_cfg) if (tau_mix_cfg is not None) else tau_pair
                #     k   = int(self._tome_info.get("merge_k", 3))
                #     print("merge_wattn_softk()\n")
                #     x_cat, size_cat = merge_wattn_softk(
                #         metric=metric_cat, x=x_cat, cls_num=cls_num * r_f,
                #         r=r_pre_eff, k=k, tau_pair=tau_pair, tau_mix=tau_mix,
                #         size=size_cat, tag="wattn_softk-pre",
                #     )

                # elif self._tome_info.get("merge_mode", "wavg") == "attn":
                #     tau_pair = float(self._tome_info.get("merge_tau", 0.07))
                #     tau_mix_cfg = self._tome_info.get("merge_tau_mix", None)
                #     tau_mix = float(tau_mix_cfg) if (tau_mix_cfg is not None) else tau_pair
                #     # attention-weighted merge: metric_cat을 유사도로 사용
                #     print(f"merge_wattn()\n")
                #     x_cat, size_cat = merge_wattn(
                #         merge=merge_idx,
                #         merge_unused=merge_unused,
                #         metric=metric_cat,
                #         x=x_cat,
                #         cls_num=cls_num * r_f,
                #         r=r_pre_eff,
                #         tau=tau_pair,
                #         size=size_cat,
                #     )
                #     if dbg:
                #         size_before = size_cat.clone()
                #         # 보존도 측정
                #         with torch.no_grad():
                #             # merge 전 입력 (예시: metric_post, x_before)
                #             # merge 후 결과 (x, self._tome_info["size"])
                #             sim = F.cosine_similarity(
                #                 x.detach(), 
                #                 F.normalize(x.detach(), dim=-1),  # surrogate 복원 버전
                #                 dim=-1
                #             )
                #             print(f"[ToMe/qual] recon-cos mean={sim.mean():.4f}, "
                #                 f"p5={sim.quantile(0.05):.4f}, p95={sim.quantile(0.95):.4f}")
                #             print(f"[ToMe/qual] size-sum before={size_before.sum().item():.2f}, "
                #                 f"after={self._tome_info['size'].sum().item():.2f}")

                else:
                    # bipartite 인덱스(soft) 계산
                    merge_idx, merge_unused = bipartite_soft_matching(
                        metric_cat, r_pre_eff, cls_num=cls_num * r_f, r_f=r_f
                    )
                    print("merge_wavg()  [pre]")
                    x_cat, size_cat = merge_wavg(merge_idx, x_cat, size_cat)
                    if dbg:
                        size_before = size_cat.clone()
                        # 보존도 측정
                        with torch.no_grad():
                            # merge 전 입력 (예시: metric_post, x_before)
                            # merge 후 결과 (x, self._tome_info["size"])
                            sim = F.cosine_similarity(
                                x.detach(), 
                                F.normalize(x.detach(), dim=-1),  # surrogate 복원 버전
                                dim=-1
                            )
                            print(f"[ToMe/qual] recon-cos mean={sim.mean():.4f}, "
                                f"p5={sim.quantile(0.05):.4f}, p95={sim.quantile(0.95):.4f}")
                            print(f"[ToMe/qual] size-sum before={size_before.sum().item():.2f}, "
                                f"after={self._tome_info['size'].sum().item():.2f}")


                # 토큰 수 업데이트
                token_num_cat = token_num_cat - r_pre_eff

            # 상태 복원
            self._tome_info["cls_num"]   = cls_num * r_f
            self._tome_info["token_num"] = token_num_cat          # ★ r_f로 나누지 않음
            self._tome_info["frame_num"] = self._tome_info["frame_num"] // r_f
            self._tome_info["size"] = size_cat

            # 배치 축 되돌리기: (B//r_f, T', C) -> (B, T', C)
            x = x_cat.reshape(bsz // r_f, -1, embed_dim)
            self._tome_info["size"] = size_cat.reshape(bsz // r_f, -1, 1)

            self._tome_info["cls_num"]   = cls_num * r_f
            self._tome_info["token_num"] = x.size(1)           # ★ x.size(1)로 ‘사실상 길이’ 기록
            self._tome_info["frame_num"] = prev_frames  // r_f
            if dbg:
                print(f"[ToMeBlock/pre] DONE frame-merge: after x={tuple(x.shape)}  "
                      f"frames={self._tome_info['frame_num']} tokens={self._tome_info['token_num']} cls={self._tome_info['cls_num']}")

        

        # ------ self-attn ------
        attn_size = self._tome_info["size"] if self._tome_info.get("prop_attn", False) else None
        if dbg:
            print(f"[ToMeBlock/attn-in] x={tuple(x.shape)}  size={None if attn_size is None else tuple(attn_size.shape)}")
        x_attn, metric_post = self.attn(self.ln_1(x), attn_size)  # metric_post: K-mean (ToMeAttention에서 반환)
        if dbg:
            print(f"[ToMeBlock/attn-out] x={tuple(x_attn.shape)}  metric(Kmean)={None if metric_post is None else tuple(metric_post.shape)}")
        x = x + x_attn

        # ------ post-attn merge (토큰 병합) ------
        r_post = int(M_token_num[-1])
        if dbg:
            print(f"[ToMeBlock/post-merge1] r1={r_post}  before: x={tuple(x.shape)}, size={None if self._tome_info['size'] is None else tuple(self._tome_info['size'].shape)}")

        token_num_now = int(self._tome_info.get("token_num", x.size(1)) or x.size(1))
        cls_now = int(self._tome_info.get("cls_num", 1) or 1)
        r_post_eff = _cap_r_and_check(token_num_now, cls_now, r_post)

        if r_post_eff > 0:
            # metric_post가 None이 되지 않게 보장 (ToMeAttention이 K-mean 반환)
            if metric_post is None:
                # 안전장치: x 기반 surrogate metric
                metric_post = F.normalize(self.ln_1(x).detach(), dim=-1, eps=1e-6)


            if self._tome_info.get("merge_mode", "wavg") == "cos_coattn":
                print("merge_cos_coattn_pairwise()  [post]")
                co_attn_proj = self._tome_info["co_attn_proj"]
                x, self._tome_info["size"] = merge_cos_coattn_pairwise(
                    metric=metric_post,
                    x=x,
                    cls_num=cls_now,
                    r=r_post_eff,
                    co_attn_proj=co_attn_proj,
                    size=self._tome_info["size"],
                    tag="cos_coattn_pair-post",
                )
            # if self._tome_info.get("merge_mode", "wavg") == "cos_coattn_min":
            #     co_attn_proj = self._tome_info["co_attn_proj"]
            #     x, self._tome_info["size"] = merge_cos_coattn_min(
            #         metric=metric_post, x=x, cls_num=cls_now, r=r_post_eff,
            #         co_attn_proj=co_attn_proj, size=self._tome_info["size"], tag="cos_coattn_min-post",
            #     )


            # elif self._tome_info.get("merge_mode", "wavg") == "cos_coattn":
            #     tau = float(self._tome_info.get("merge_tau", 0.07))
            #     k = int(self._tome_info.get("merge_k", 3))
            #     co_attn_proj = self._tome_info["co_attn_proj"] # 모델에서 전달받은 모듈
                
            #     x_ln = self.ln_1(x)  # ★ D차원 입력
            #     x, self._tome_info["size"] = merge_cos_then_coattn(
            #         metric=metric_post, x=x, cls_num=cls_now,
            #         metric=metric_post, x=x, x_for_proj=x_ln, cls_num=cls_now,
            #         r=r_post_eff, k=k, tau=tau,
            #         co_attn_proj=co_attn_proj,
            #         size=self._tome_info["size"], tag="cos_coattn-post",
            #     )
            
            # elif self._tome_info.get("merge_mode", "wavg") == "attn_softk":
            #     tau_pair = float(self._tome_info.get("merge_tau", 0.07))
            #     tau_mix_cfg = self._tome_info.get("merge_tau_mix", None)
            #     tau_mix = float(tau_mix_cfg) if (tau_mix_cfg is not None) else tau_pair
            #     k   = int(self._tome_info.get("merge_k", 3))
            #     x, self._tome_info["size"] = merge_wattn_softk(
            #         metric=metric_post, x=x, cls_num=cls_now,
            #         r=r_post_eff, k=k, tau_pair=tau_pair, tau_mix=tau_mix,
            #         size=self._tome_info["size"], tag="wattn_softk-post",
            #     )

            # elif self._tome_info.get("merge_mode", "wavg") == "attn":
            #     tau = float(self._tome_info.get("merge_tau", 0.07))
            #     x, self._tome_info["size"] = merge_wattn(
            #             merge=merge_idx,
            #             merge_unused=merge_unused,
            #             metric=metric_post,
            #             x=x,
            #             cls_num=cls_now,
            #             r=r_post_eff,
            #             tau=tau,
            #             size=self._tome_info["size"],
            #     )
            else:
                merge_idx, merge_unused = bipartite_soft_matching(
                metric_post, r_post_eff, cls_num=cls_now, r_f=1)
                x, self._tome_info["size"] = merge_wavg(merge_idx, x, self._tome_info["size"])

            self._tome_info["token_num"] = x.size(1)  

        # ------ MLP ------
        x = x + self.mlp(self.ln_2(x))
        if dbg:
            print(f"[ToMeBlock/post-merge1] x={tuple(x.shape)}  tome_info.tokens={self._tome_info['token_num']}")
            print(f"[ToMeBlock] EXIT   x={tuple(x.shape)}  frames={self._tome_info['frame_num']}  tokens={self._tome_info['token_num']}  cls={self._tome_info['cls_num']}")

        new_T = x.size(1)
        exp_drop = (r_pre_eff if r_pre_eff else 0) + (r_post_eff if r_post_eff else 0)

        if r_f == 1:
            # 프레임 패킹이 없으면 T는 정확히 r_post_eff만큼만 줄어야(내 코드에서는 pre는 없음)
            # (네 설정에 따라 pre가 없으면 exp_drop=r_post_eff)
            pass

        print(f"[ToMeBlock] CHECK  frames: {prev_frames}→{self._tome_info['frame_num']} | "
            f"cls: {prev_cls}→{self._tome_info['cls_num']} | "
            f"T: {prev_T}→{new_T}  (expected drop ≈ {exp_drop})")
        
        if dbg:
            assert x.size(1) == int(self._tome_info["token_num"]), \
                f"token_num mismatch: x.T={x.size(1)} vs tome_info={self._tome_info['token_num']}"
            assert self._tome_info["size"] is None or self._tome_info["size"].shape[:2] == x.shape[:2], \
                f"size shape mismatch: {tuple(self._tome_info['size'].shape)} vs {tuple(x.shape)}"

        return x


class ToMeAttention(Attention):
    """
    원본 Attention을 대체.
    반환: (attended_x, metric)  — 여기서 metric은 K의 평균(=토큰 중요도 proxy)
    """

    def forward(self, x: torch.Tensor, size: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        dbg = bool(self._tome_info.get("debug", False))
        bsz, tgt_len, embed_dim = x.size()

        # QKV
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias).reshape(
            bsz, tgt_len, 3, self.num_heads, embed_dim // self.num_heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # LoRA 델타
        qkv_delta = F.linear(x, self.TVPt_LoRA_a)
        qkv_delta = F.linear(qkv_delta, self.TVPt_LoRA_b).reshape(
            bsz, tgt_len, 3, self.num_heads, embed_dim // self.num_heads
        ).permute(2, 0, 3, 1, 4)
        q_delta, k_delta, v_delta = qkv_delta.unbind(0)

        q, k, v = q + q_delta, k + k_delta, v + v_delta

        # scaled dot-product
        q = q * self.scaling
        attn = (q @ k.transpose(-2, -1))  # (B, H, T, T)

        if size is not None:
            # ★ 안전 가드: 길이 불일치 시 잘라내거나 패딩
            if size.shape[1] != tgt_len:
                if dbg:
                    print(f"[ToMeAttn] resize size from {tuple(size.shape)} to (B,{tgt_len},1)")
                if size.shape[1] > tgt_len:
                    size = size[:, :tgt_len, :]
                else:
                    pad_len = tgt_len - size.shape[1]
                    size = F.pad(size, (0, 0, 0, pad_len))  # (B, T, 1)로 우측 패딩
            attn = attn + size.log()[:, None, None, :, 0]

        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(bsz, tgt_len, embed_dim)
        out = F.linear(out, self.out_proj.weight, self.out_proj.bias)

        # metric: 헤드 평균 K (B, T, C/H) -> 간단히 평균집계 후 (B,T,C’)로 사용
        metric = k.mean(1)  # (B, T, C_head)
        return out, metric


def apply_patch(model: CLIP, trace_source: bool = False, prop_attn: bool = True):
    """
    - Attention → ToMeAttention 교체 (metric 반환)
    - ResidualAttentionBlock → ToMeBlock 교체 (pre/post merge + 가드)
    - _tome_info 공유 텐서 등록
    """
    model._tome_info = {
        "frame_num": 0,
        "token_num": 0,
        "cls_num": 0,
        "size": None,
        "source": None,
        "trace_source": bool(trace_source),
        "prop_attn": bool(prop_attn),
        # 외부에서 설정 가능한 옵션 (없으면 기본값 사용)
        # "merge_mode": "wavg" or "attn"
        "merge_tau": float,
        "merge_tau_mix": Optional[float],
        "merge_k": int
    }
    
    for module in model.visual.transformer.modules():
        if isinstance(module, ResidualAttentionBlock):
            module.__class__ = ToMeBlock
            module._tome_info = model._tome_info
        elif isinstance(module, Attention):
            module.__class__ = ToMeAttention
            module._tome_info = model._tome_info
