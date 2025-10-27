# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------

import math
from typing import Callable, Tuple

import torch
import logging
import torch.nn.functional as F
import torch.nn as nn

logger = logging.getLogger(__name__)

# --------------------------------------------------------
# Utilities
# --------------------------------------------------------

def do_nothing(x, mode=None):
    return x

class _CoProj(nn.Module):
    def __init__(self, d):
        super().__init__()
        # queries / keys / values
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        # concat([a', b']) -> merged
        self.Wm = nn.Linear(2 * d, d, bias=True)

        nn.init.xavier_uniform_(self.Wq.weight)
        nn.init.xavier_uniform_(self.Wk.weight)
        nn.init.xavier_uniform_(self.Wv.weight)
        nn.init.xavier_uniform_(self.Wm.weight)
        nn.init.zeros_(self.Wm.bias)

# def merge_cos_coattn_pairwise(
#     *,
#     metric: torch.Tensor,
#     x: torch.Tensor,
#     cls_num: int,
#     r: int,
#     co_attn_proj: nn.Module,
#     size: torch.Tensor | None,
#     tag: str = "cos_coattn_pair"
# ) -> Tuple[torch.Tensor, torch.Tensor]:
#     if size is None:
#         size = torch.ones_like(x[..., 0:1])

#     B, T, C = x.shape
#     n_patch = T - int(cls_num)
#     if r <= 0 or n_patch < 2:
#         return x, size

#     # 1) 코사인으로 후보 쌍 선택 (unm/src/dst + parity)  — 인덱스만 뽑음
#     with torch.no_grad():
#         cand = _cos_candidates_min(metric if metric is not None else x.detach(), cls_num, r)
#     if cand is None:
#         return x, size
#     unm_idx, src_idx, dst_idx, parity_even = cand  # (B,Ta-r,1), (B,r,1), (B,r,1)

#     # 2) co-attn은 오직 특징 텐서(x)에 대해서만 계산 (size에는 절대 투영/softmax 적용 금지)
#     x_cls = x[..., :cls_num, :]
#     x_pt  = x[..., cls_num:, :]

#     if parity_even:
#         a, b = x_pt[..., ::2, :], x_pt[..., 1::2, :]
#     else:
#         b, a = x_pt[..., ::2, :], x_pt[..., 1::2, :]

#     ui = unm_idx.long().to(x.device)
#     si = src_idx.long().to(x.device)
#     di = dst_idx.long().to(x.device)

#     a_src = a.gather(-2, si.expand(B, si.shape[1], C))  # (B,r,C)
#     b_dst = b.gather(-2, di.expand(B, di.shape[1], C))  # (B,r,C)

#     # --- 정석 co-attn: 양방향 업데이트 후 concat → Wm ---
#     # Wq, Wk, Wv, Wm = co_attn_proj.Wq, co_attn_proj.Wk, co_attn_proj.Wv, co_attn_proj.Wm
#     # if (Wq.in_features != C) or (Wk.in_features != C) or (Wv.in_features != C) or (Wm.in_features != 2*C):
#     #     raise RuntimeError(
#     #         f"[co-attn] proj dim mismatch: token dim={C}, "
#     #         f"Wq/Wk/Wv.in={[Wq.in_features, Wk.in_features, Wv.in_features]}, Wm.in={Wm.in_features}. "
#     #         f"Initialize _CoProj with vision width."
#     #     )
    
#     # scale = 1.0 / (C ** 0.5)

#     # # pair의 key/value 묶음 (길이 2 시퀀스)
#     # k_pair = torch.stack([Wk(a_src), Wk(b_dst)], dim=-2)  # (B,r,2,C)
#     # v_pair = torch.stack([a_src, b_dst], dim=-2)  # (B,r,2,C)

#     # # a' = softmax(q_a @ K_pair^T) · V_pair
#     # q_a = Wq(a_src)                                       # (B,r,C)
#     # logits_a = (q_a.unsqueeze(-2) @ k_pair.transpose(-1, -2)).squeeze(-2) * scale  # (B,r,2)
#     # alpha_a  = F.softmax(logits_a, dim=-1).unsqueeze(-1)                           # (B,r,2,1)
#     # a_prime  = (alpha_a * v_pair).sum(dim=-2)                                      # (B,r,C)

#     # # b' = softmax(q_b @ K_pair^T) · V_pair   (동일 key/value에 대해 b를 query로)
#     # q_b = Wq(b_dst)                                       # (B,r,C)
#     # logits_b = (q_b.unsqueeze(-2) @ k_pair.transpose(-1, -2)).squeeze(-2) * scale  # (B,r,2)
#     # alpha_b  = F.softmax(logits_b, dim=-1).unsqueeze(-1)                           # (B,r,2,1)
#     # b_prime  = (alpha_b * v_pair).sum(dim=-2)                                      # (B,r,C)

#     # # concat([a′, b′]) → Wm
#     # merged_x = Wm(torch.cat([a_prime, b_prime], dim=-1))                           # (B,r,C)

#     # # 3) 고정된 인덱스/경로를 사용해 x/size 모두 병합하는 merge_fn 정의
#     # #    - 특징 텐서(Cz==C) 경로: 위에서 만든 merged_x를 쓰되, 인덱스에 맞춰 scatter
#     # #    - size 텐서(Cz==1) 경로: 단순 합산( dst += src ), unm은 그대로 유지
#     # def merge_fn(z: torch.Tensor, mode: str = "sum") -> torch.Tensor:
#     #     z_cls = z[..., :cls_num, :]
#     #     z_pt  = z[..., cls_num:, :]

#     #     if parity_even:
#     #         za, zb = z_pt[..., ::2, :], z_pt[..., 1::2, :]
#     #     else:
#     #         zb, za = z_pt[..., ::2, :], z_pt[..., 1::2, :]

#     #     Bz, Ta_z, Cz = za.shape

#     #     z_unm = za.gather(-2, ui.expand(Bz, ui.shape[1], Cz))   # (B,Ta-r,Cz)
#     #     z_src = za.gather(-2, si.expand(Bz, si.shape[1], Cz))   # (B,r,Cz)
#     #     z_dst = zb.gather(-2, di.expand(Bz, di.shape[1], Cz))   # (B,r,Cz)

#     #     zb_out = zb.clone()
#     #     if Cz == 1:
#     #         # === size 경로: 순수 합 ===
#     #         z_merged = z_dst + z_src                             # (B,r,1)
#     #     else:
#     #         # === 특징 경로: 정석 co-attn + concat→Wm의 결과를 사용 ===
#     #         # (Cz==C 를 가정; 안전 가드)
#     #         if Cz != C:
#     #             raise RuntimeError(f"[co-attn merge] channel mismatch: z.C={Cz}, expect {C}")
#     #         z_merged = merged_x                                  # (B,r,C)

#     #     zb_out = zb_out.scatter_reduce(-2, di.expand(Bz, di.shape[1], Cz), z_merged, reduce=mode)
#     #     out = torch.cat([z_cls, z_unm, zb_out], dim=1)
#     #     return out
#     Wq, Wk = co_attn_proj.Wq, co_attn_proj.Wk
#     if (Wq.in_features != C) or (Wk.in_features != C):
#         raise RuntimeError(
#             f"[co-attn] proj dim mismatch: token dim={C}, Wq.in={Wq.in_features}, Wk.in={Wk.in_features}. "
#             f"Initialize _CoProj with vision width."
#         )
#     scale = 1.0 / (C ** 0.5)

#     q_a = Wq(a_src)          # (B,r,C)
#     q_b = Wq(b_dst)          # (B,r,C)
#     k_a = Wk(a_src)          # (B,r,C)
#     k_b = Wk(b_dst)          # (B,r,C)

#     # K = [k_dst, k_src] 순서 고정(0=dst, 1=src)
#     K_pair = torch.stack([k_b, k_a], dim=-2)  # (B,r,2,C)

#     # a->{dst,src}
#     logits_a = (q_a.unsqueeze(-2) @ K_pair.transpose(-1, -2)).squeeze(-2) * scale  # (B,r,2)
#     w_a = F.softmax(logits_a, dim=-1)  # (B,r,2)

#     # b->{dst,src}
#     logits_b = (q_b.unsqueeze(-2) @ K_pair.transpose(-1, -2)).squeeze(-2) * scale  # (B,r,2)
#     w_b = F.softmax(logits_b, dim=-1)  # (B,r,2)

#     # 대칭 평균 풀링: 최종 스칼라 가중치 (dst/src 각각)
#     # index 0=dst, 1=src  (위 K_pair와 일치)
#     # w_dst = 0.5 * (w_a[..., 0:1] + w_b[..., 0:1])  # (B,r,1)
#     # w_src = 0.5 * (w_a[..., 1:2] + w_b[..., 1:2])  # (B,r,1)

#     # sum 버전
#     w_dst = (w_a[..., 0:1] + w_b[..., 0:1])  # (B,r,1)
#     w_src = (w_a[..., 1:2] + w_b[..., 1:2])  # (B,r,1)

#     # 4) 고정된 (ui,si,di,w_dst,w_src)로 어떤 텐서 z에도 동일 병합 수행
#     def merge_fn(z: torch.Tensor, mode: str = "sum") -> torch.Tensor:
#         z_cls = z[..., :cls_num, :]
#         z_pt  = z[..., cls_num:, :]

#         if parity_even:
#             za, zb = z_pt[..., ::2, :], z_pt[..., 1::2, :]
#         else:
#             zb, za = z_pt[..., ::2, :], z_pt[..., 1::2, :]

#         Bz, Ta_z, Cz = za.shape

#         # gather
#         z_unm = za.gather(-2, ui.expand(Bz, ui.shape[1], Cz))  # (B,Ta-r,Cz)
#         z_src = za.gather(-2, si.expand(Bz, si.shape[1], Cz))  # (B,r,Cz)
#         z_dst = zb.gather(-2, di.expand(Bz, di.shape[1], Cz))  # (B,r,Cz)

#         # mean-pooled co-attn 가중치로 혼합
#         z_merged = w_dst * z_dst + w_src * z_src               # (B,r,Cz)

#         # dst 위치에 누적(합산) — wavg 경로에서 SUM 공간으로 쓰임
#         zb_out = zb.clone()
#         zb_out = zb_out.scatter_reduce(-2, di.expand(Bz, di.shape[1], Cz), z_merged, reduce=mode)

#         return torch.cat([z_cls, z_unm, zb_out], dim=1)

#     # 4) 공통 파이프라인: SUM → ÷size  (특징/size 각각 위 분기 로직으로 처리)
#     return merge_wavg(merge_fn, x, size=size, tag=tag)

# 비대칭 co-attn
def merge_cos_coattn_pairwise(
    *,
    metric: torch.Tensor,
    x: torch.Tensor,
    cls_num: int,
    r: int,
    co_attn_proj: nn.Module,
    size: torch.Tensor | None,
    tag: str = "cos_coattn_pair"
) -> Tuple[torch.Tensor, torch.Tensor]:
    if size is None:
        size = torch.ones_like(x[..., 0:1])

    B, T, C = x.shape
    n_patch = T - int(cls_num)
    if r <= 0 or n_patch < 2:
        return x, size

    # 코사인으로 후보 쌍 선택
    with torch.no_grad():
        cand = _cos_candidates_min(metric if metric is not None else x.detach(), cls_num, r)
    if cand is None:
        return x, size
    unm_idx, src_idx, dst_idx, parity_even = cand  # (B,Ta-r,1), (B,r,1), (B,r,1)

    # 쌍별 co-attn 가중치 x로만 계산함
    x_cls = x[..., :cls_num, :]
    x_pt  = x[..., cls_num:, :]

    if parity_even: #::2 는 짝수, 1::2 는 홀수
        a, b = x_pt[..., ::2, :], x_pt[..., 1::2, :]
    else:
        b, a = x_pt[..., ::2, :], x_pt[..., 1::2, :] 

    Ta, Tb = a.shape[1], b.shape[1]
    ui = unm_idx.long().to(x.device)
    si = src_idx.long().to(x.device)
    di = dst_idx.long().to(x.device)

    a_src = a.gather(-2, si.expand(B, si.shape[1], C))  # (B,r,C)
    b_dst = b.gather(-2, di.expand(B, di.shape[1], C))  # (B,r,C)

    # Wq/Wk는 x 에만 적용해서 쌍별 softmax 가중치 뽑기ㅏ
    Wq, Wk = co_attn_proj.Wq, co_attn_proj.Wk
    if (Wq.in_features != C) or (Wk.in_features != C):
        raise RuntimeError(
            f"[co-attn] proj dim mismatch: token dim={C}, Wq.in={Wq.in_features}, Wk.in={Wk.in_features}. "
            f"Initialize _CoProj with vision width."
        )

    scale = 1.0 / (C ** 0.5)
    q = Wq(b_dst)                                    # (B,r,C)
    k = torch.stack([Wk(b_dst), Wk(a_src)], dim=-2)  # (B,r,2,C)
    logits = (q.unsqueeze(-2) @ k.transpose(-1, -2)).squeeze(-2) * scale  # (B,r,2)
    w = F.softmax(logits, dim=-1)                    # (B,r,2)
    w_dst = w[..., 0:1]                              # (B,r,1)
    w_src = w[..., 1:1+1]                            # (B,r,1)

    # 3) "가중치 고정" 후, 어떤 텐서 z에도 동일 인덱스/가중치로 병합하는 merge_fn 정의
    def merge_fn(z: torch.Tensor, mode: str = "sum") -> torch.Tensor:
        """
        z: (B,T,Cz) 또는 (B,T,1). 여기서는 Wq/Wk 호출 절대 금지!
        같은 인덱스/같은 w_dst,w_src로 pairwise 병합만 수행.
        """
        z_cls = z[..., :cls_num, :]
        z_pt  = z[..., cls_num:, :]

        if parity_even:
            za, zb = z_pt[..., ::2, :], z_pt[..., 1::2, :]
        else:
            zb, za = z_pt[..., ::2, :], z_pt[..., 1::2, :]

        Bz, Ta_z, Cz = za.shape
        Tb_z = zb.shape[1]

        # gather
        z_unm = za.gather(-2, ui.expand(Bz, ui.shape[1], Cz))   # (B,Ta-r,Cz)
        z_src = za.gather(-2, si.expand(Bz, si.shape[1], Cz))   # (B,r,Cz)
        z_dst = zb.gather(-2, di.expand(Bz, di.shape[1], Cz))   # (B,r,Cz)

        # pairwise mix: merged = w_dst * dst + w_src * src
        z_merged = w_dst * z_dst + w_src * z_src                # (B,r,Cz)

        # dst 위치에 set/누적 — scatter로 치환(set)에 가까운 누적을 구현
        zb_out = zb.clone()
        zb_out = zb_out.scatter_reduce(-2, di.expand(Bz, di.shape[1], Cz), z_merged, reduce=mode)

        # 재조립: [CLS | a_unm | b_out]
        out = torch.cat([z_cls, z_unm, zb_out], dim=1)
        return out

    # 4) 공통 파이프라인: SUM → ÷size
    return merge_wavg(merge_fn, x, size=size, tag=tag)

@torch.no_grad()
def _cos_candidates_min(metric, cls_num, r):
    m = F.normalize(metric, dim=-1)
    m_pt = m[:, cls_num:, :]
    if m_pt.shape[1] < 2: 
        return None
    parity_even = (cls_num % 2 == 0)
    if parity_even:
        a, b = m_pt[..., ::2, :], m_pt[..., 1::2, :]
    else:
        b, a = m_pt[..., ::2, :], m_pt[..., 1::2, :]

    scores = a @ b.transpose(-1, -2)                 # (B, Ta, Tb)
    node_max, node_idx = scores.max(dim=-1)          # (B, Ta)
    edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]  # (B, Ta,1)

    Ta, Tb = a.shape[1], b.shape[1]
    r_max = int(min(Ta, Tb))
    r = int(min(max(r, 0), r_max))
    if r == 0: 
        return None

    # 상위 r개 src 선택, 그에 대응하는 dst 인덱스
    unm_idx = edge_idx[..., r:, :].sort(dim=1)[0]    # (B,Ta-r,1) 유지
    src_idx = edge_idx[..., :r, :]                   # (B,r,1)
    dst_idx = node_idx[..., None].gather(-2, src_idx)# (B,r,1)
    return unm_idx, src_idx, dst_idx, parity_even


def merge_cos_then_coattn(
    *,
    metric: torch.Tensor,
    x: torch.Tensor,
    x_for_proj: torch.Tensor | None,
    cls_num: int,
    r: int,
    k: int,
    tau: float,
    co_attn_proj: nn.Module, # 학습된 Wq, Wk 모듈을 전달받음
    size: torch.Tensor,
    tag: str = "cos_coattn"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    1. 코사인 유사도로 병합할 후보(r개)를 선정.
    2. 후보 그룹 내에서 학습 가능한 Co-attention으로 점수를 재계산.
    3. 최종 점수로 Soft-TopK 병합을 수행.
    """
    if size is None:
        size = torch.ones_like(x[..., 0:1])
    B, T, C = x.shape
    n_patch = T - int(cls_num)
    if r <= 0 or n_patch < 2:
        return x, size

    # --- 1. 코사인 유사도로 후보 선정 (unm_idx, src_idx만 사용) ---
    # 이 부분은 휴리스틱이므로 no_grad로 유지 가능
    with torch.no_grad():
        cand = _cos_candidates(metric if metric is not None else x.detach(), cls_num, r)
    if cand is None: return x, size
    unm_idx, src_idx, _, parity_even = cand

    # --- 2. Co-attention 점수 계산 (학습 가능한 부분, no_grad 없음!) ---
    m = F.normalize(metric if metric is not None else x, dim=-1) # 여기서는 그래디언트 흘려보냄
    m_pt = m[:, cls_num:, :]

    z = x_for_proj if (x_for_proj is not None) else x
    z_pt = z[:, cls_num:, :]
    if m_pt.shape[1] < 2: return x, size
    
    if parity_even:
        a, b = z_pt[..., ::2, :], z_pt[..., 1::2, :]
    else:
        b, a = z_pt[..., ::2, :], z_pt[..., 1::2, :]

    Ta, Tb = a.shape[1], b.shape[1]
    if Ta == 0 or Tb == 0: return x, size

    # 학습된 Wq, Wk로 점수 계산
    scale = 1.0 / (C ** 0.5)
    qa, kb = co_attn_proj.Wq(a), co_attn_proj.Wk(b)
    scores = (qa @ kb.transpose(-1, -2)) * scale # (B, Ta, Tb)

    # --- 3. Co-attention 점수를 사용하여 Soft-TopK 병합 수행 ---
    # tau_mix는 tau와 동일하게 사용 (필요시 별도 파라미터 추가)
    unm_idx, src_idx, topk_idx, topk_w, r_eff = _soft_topk_indices(
         scores, r=r, k=k, tau_pair=tau, tau_mix=tau
    )
    if r_eff == 0:
        return x, size
    
    merge_fn = build_softk_merge_from_indices(
        cls_num=cls_num,
        unm_idx=unm_idx, src_idx=src_idx,
        topk_dst_idx=topk_idx, topk_w=topk_w,
        parity_even=parity_even,
    )
    
    return merge_wavg(merge_fn, x, size=size, tag=tag)


@torch.no_grad()
def _cos_candidates(metric, cls_num, r):
    # 기존 bipartite_soft_matching의 인덱스 경로만 재사용
    from .module_tome_merge import build_merge_from_indices  # 자기파일이므로 생략 가능
    # normalize
    m = F.normalize(metric, dim=-1)
    m_pt = m[:, cls_num:, :]
    if m_pt.shape[1] < 2: return None
    parity_even = (cls_num % 2 == 0)
    if parity_even:
        a, b = m_pt[..., ::2, :], m_pt[..., 1::2, :]
    else:
        b, a = m_pt[..., ::2, :], m_pt[..., 1::2, :]

    scores = a @ b.transpose(-1, -2)      # (B,Ta,Tb)
    node_max, node_idx = scores.max(dim=-1)          # (B,Ta)
    edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]  # (B,Ta,1)

    Ta, Tb = a.shape[1], b.shape[1]
    r_max = int(min(Ta, Tb))
    r = int(min(max(r, 0), r_max))
    if r == 0: return None

    unm_idx = edge_idx[..., r:, :].sort(dim=1)[0]
    src_idx = edge_idx[..., :r, :]
    dst_idx = node_idx[..., None].gather(-2, src_idx)       # (B,r,1)
    return unm_idx, src_idx, dst_idx, parity_even

# def merge_cos_coattn(
#     *, metric: torch.Tensor, x: torch.Tensor, cls_num: int, r: int,
#     tau: float, size: torch.Tensor, agree_gamma: float = 0.0,
#     alpha_mix: float = 1.0, tag: str = "cos_coattn"
# ):
#     if size is None:
#         size = torch.ones_like(x[..., 0:1])
#     B, T, C = x.shape
#     n_patch = T - int(cls_num)
#     if r <= 0 or n_patch < 2:
#         return x, size

#     # 1) 코사인 후보
#     cand = _cos_candidates(metric if metric is not None else x.detach(), cls_num, r)
#     if cand is None: return x, size
#     unm_idx, src_idx, dst_idx, parity_even = cand

#     # 2) co-attn 점수
#     m = F.normalize(metric if metric is not None else x.detach(), dim=-1)
#     out = _coattn_symmetric_scores(m, cls_num, tau)
#     if out is None:
#         # co-attn 실패시 코사인 결과로 병합(안전)
#         merge_fn = build_merge_from_indices(cls_num=cls_num, unm_idx=unm_idx, src_idx=src_idx,
#                                             dst_idx=dst_idx, parity_even=parity_even)
#         return merge_wavg(merge_fn, x, size=size, tag=tag)

#     S_sym, _ = out                # (B,Ta,Tb)
#     # 3) 재배정: co-attn argmax (또는 cos/co-attn 블렌딩)
#     Ta, Tb = S_sym.shape[1], S_sym.shape[2]
#     node_max, node_idx_sym = S_sym.max(dim=-1)  # (B,Ta)
#     dst_idx_sym = node_idx_sym[..., None].gather(-2, src_idx)  # (B,r,1)

#     # 블렌딩/임계치 (옵션)
#     if alpha_mix < 1.0 or agree_gamma > 0.0:
#         # 원래 dst와 co-attn dst 중 선택
#         # 규칙: co-attn 점수 >= gamma 이거나 alpha_mix==1.0이면 co-attn dst 채택
#         sel = torch.ones_like(dst_idx_sym)
#         if agree_gamma > 0.0:
#             # 각 src행의 co-attn 최대값을 확인
#             s_sel = S_sym.gather(dim=1, index=src_idx.expand(B, src_idx.shape[1], Tb))  # (B,r,Tb)
#             s_max = s_sel.max(dim=-1, keepdim=True).values                               # (B,r,1)
#             sel = (s_max >= agree_gamma).long()
#         # alpha_mix는 여기선 단순 스위치(추측입니다). 필요시 점수재계산로직 추가 가능.
#         dst_idx_final = sel * dst_idx_sym + (1 - sel) * dst_idx
#     else:
#         dst_idx_final = dst_idx_sym

#     merge_fn = build_merge_from_indices(
#         cls_num=cls_num, unm_idx=unm_idx, src_idx=src_idx,
#         dst_idx=dst_idx_final, parity_even=parity_even,
#     )
#     return merge_wavg(merge_fn, x, size=size, tag=tag)

# def merge_cos_coattn_softk(
#     *, metric: torch.Tensor, x: torch.Tensor, cls_num: int, r: int, k: int,
#     tau_pair: float, tau_mix: float | None, size: torch.Tensor, tag: str = "cos_coattn_softk"
# ):
#     if size is None:
#         size = torch.ones_like(x[..., 0:1])
#     B, T, C = x.shape
#     n_patch = T - int(cls_num)
#     if r <= 0 or n_patch < 2:
#         return x, size

#     # 1) 코사인 후보 (unm, src만 필요)
#     cand = _cos_candidates(metric if metric is not None else x.detach(), cls_num, r)
#     if cand is None: return x, size
#     unm_idx, src_idx, _, parity_even = cand

#     # 2) co-attn 대칭 점수
#     m = F.normalize(metric if metric is not None else x.detach(), dim=-1)
#     out = _coattn_symmetric_scores(m, cls_num, tau_pair)
#     if out is None:
#         # 실패시 코사인 1:1로 대체
#         dst_fallback = _cos_candidates(m, cls_num, r)[2]
#         merge_fn = build_merge_from_indices(cls_num=cls_num, unm_idx=unm_idx, src_idx=src_idx,
#                                             dst_idx=dst_fallback, parity_even=parity_even)
#         return merge_wavg(merge_fn, x, size=size, tag=tag)

#     S_sym, _ = out
#     Tb = S_sym.shape[2]
#     S_sel = S_sym.gather(dim=1, index=src_idx.expand(B, r, Tb))   # (B,r,Tb)
#     k = min(k, Tb)
#     topk_vals, topk_idx = S_sel.topk(k, dim=-1)                   # (B,r,k)
#     tau_mix = float(tau_mix if (tau_mix is not None) else tau_pair)
#     topk_w = F.softmax(topk_vals / max(tau_mix, 1e-8), dim=-1)

#     merge_fn = build_softk_merge_from_indices(
#         cls_num=cls_num, unm_idx=unm_idx, src_idx=src_idx,
#         topk_dst_idx=topk_idx, topk_w=topk_w, parity_even=parity_even,
#     )
#     return merge_wavg(merge_fn, x, size=size, tag=tag)

# ===== SOFT-TOP-K MERGE (pair selection + value mixing) =====

def build_softk_merge_from_indices(
    *,
    cls_num: int,
    unm_idx: torch.Tensor,      # (B, Ta-r, 1)
    src_idx: torch.Tensor,      # (B, r, 1)    -- rows in 'a' selected to be merged
    topk_dst_idx: torch.Tensor, # (B, r, k)    -- columns in 'b' per selected row
    topk_w: torch.Tensor,       # (B, r, k)    -- soft weights per top-k (sum=1 across k)
    parity_even: bool,
) -> Callable:
    """
    Create a merge() that distributes each selected 'src' row to its top-k 'dst' columns
    using provided weights. Works with merge_wavg (sum-space), preserving conservation.
    """
    def merge(x: torch.Tensor, mode: str = "sum") -> torch.Tensor:
        x_cls = x[..., :cls_num, :]
        x_pt  = x[..., cls_num:, :]

        if parity_even:
            a, b = x_pt[..., ::2, :], x_pt[..., 1::2, :]
        else:
            b, a = x_pt[..., ::2, :], x_pt[..., 1::2, :]

        B, Ta, C = a.shape
        Tb = b.shape[1]

        ui = unm_idx.long().to(x.device)
        si = src_idx.long().to(x.device)
        di = topk_dst_idx.long().to(x.device)
        w  = topk_w.to(x.device)

        # 안전 가드(디버그 모드)
        if __debug__:
            assert di.max().item() < Tb, f"dst index out of range: Tb={Tb}, max={di.max().item()}"
            assert si.max().item() < Ta and si.min().item() >= 0, \
                f"src index out of range: Ta={Ta}, min={si.min().item()}, max={si.max().item()}"
            assert ui.max().item() < Ta and ui.min().item() >= 0, \
                f"unm index out of range: Ta={Ta}, min={ui.min().item()}, max={ui.max().item()}"

        # gather unm/src
        unm = a.gather(dim=-2, index=ui.expand(B, ui.shape[1], C))   # (B, Ta-r, C)
        src = a.gather(dim=-2, index=si.expand(B, si.shape[1], C))   # (B, r, C)

        # prepare dst
        dst = b.clone()  # (B, Tb, C)

        # weights and indices
        # shapes: topk_dst_idx (B,r,k) -> (B,r,k,1), topk_w (B,r,k) -> (B,r,k,1)
        didx = di[..., None].expand(B, di.shape[1], di.shape[2], C)  # (B, r, k, C)
        w    = w[..., None]                                          # (B, r, k, 1) 각 src 행을 k번 복제할 준비
        src_w = (src[..., None, :]) * w                              # (B, r, k, C)  w[b,i,j] * src[b,i,:]

        # vectorize scatter: flatten r*k
        B_, r_, k_ = src_w.shape[:3]
        src_w = src_w.reshape(B_, r_ * k_, C)
        didx  = didx.reshape(B_, r_ * k_, C)

        if __debug__:
            # 모양 일치
            assert src.shape[0] == x.shape[0] and unm.shape[0] == x.shape[0], "batch mismatch"
            assert didx.shape[:2] == (src_w.shape[0], src_w.shape[1]), "idx/val length mismatch"
            # 인덱스 범위
            assert didx.max().item() < Tb and didx.min().item() >= 0, \
                f"didx out of range: [0,{Tb-1}] vs [{didx.min().item()},{didx.max().item()}]"
            # NaN/Inf 체크
            if torch.isnan(src_w).any() or torch.isinf(src_w).any():
                print("[softkDBG] WARNING: NaN/Inf detected in src_w before scatter.")

        # sum-reduce into dst along token dim
        dst = dst.scatter_reduce(-2, didx, src_w, reduce=mode)

        # reassemble
        return torch.cat([x_cls, unm, dst], dim=1)

    return merge


@torch.no_grad()
def _soft_topk_indices(
    scores: torch.Tensor,   # (B, Ta, Tb)
    r: int,                 # number of 'a' rows to merge
    k: int,                 # number of 'b' cols per row to mix
    tau_pair: float,        # temperature for picking rows (arg-sort by max)
    tau_mix: float,         # temperature for mixing among top-k columns
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, int]:
    """
    Return indices needed for soft-top-k merge.
    Outputs:
      unm_idx  : (B, Ta-r, 1)
      src_idx  : (B, r, 1)
      topk_idx : (B, r, k)
      topk_w   : (B, r, k)  (softmax over k)
      parity_even: bool
      r_max    : int
    """
    B, Ta, Tb = scores.shape
    node_max, node_idx = scores.max(dim=-1)                 # (B, Ta)
    edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]  # (B, Ta, 1)

    r_max = int(min(Ta, Tb))
    r = int(min(max(r, 0), r_max))
    if r == 0:
        # dummy safe tensors
        return None, None, None, None, True, 0

    unm_idx = edge_idx[..., r:, :]          # (B, Ta-r, 1)
    src_idx = edge_idx[..., :r, :]          # (B, r, 1)
    unm_idx = unm_idx.sort(dim=1)[0]

    # take top-k within each selected row
    # tau_mix: k개 dst 사이의 가중치 샤프니스 제어
    k = int(min(max(k, 1), Tb)) # 선택된 r 개가 분산해서 보낼 b의 개수
    # gather rows
    S_sel = scores.gather(dim=1, index=src_idx.expand(B, r, Tb))  # (B, r, Tb) r개의 a-row에 대해 전체 Tb 목적지 열 점수를 gather
    topk_vals, topk_idx = S_sel.topk(k, dim=-1)                   # (B, r, k) 각 row별 Top-k 열 pick

    # mixing weights across k
    topk_w = F.softmax(topk_vals / max(tau_mix, 1e-8), dim=-1)    # (B, r, k)

    dev = scores.device
    # sort unm indices for stability
    # unm_idx = unm_idx.sort(dim=1)[0]
    unm_idx = unm_idx.long().to(dev)
    src_idx  = src_idx.long().to(dev) 
    topk_idx = topk_idx.long().to(dev) # 분산해서 보낼 b의 인덱스
    topk_w   = topk_w.to(dev) # a가 k개의 b 인덱스로 분산될 가중치 softmax

    return unm_idx, src_idx, topk_idx, topk_w, r


def merge_wattn_softk(
    *,
    metric: torch.Tensor,   # (B, T, C)
    x: torch.Tensor,        # (B, T, C)
    cls_num: int,
    r: int,
    k: int = 3,
    tau_pair: float = 0.07,
    tau_mix: float | None = None,
    size: torch.Tensor | None = None,
    tag: str = "wattn_softk",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Soft-top-k pair selection (attn-based) + soft value mixing, then wavg pipeline for conservation.
    """
    B, T, C = x.shape
    if size is None:
        size = torch.ones_like(x[..., 0:1])

    n_patch = T - int(cls_num)
    if r <= 0 or n_patch < 2:
        return x, size

    if metric is None or metric.shape != x.shape:
        metric = x.detach()
    m = F.normalize(metric, dim=-1)

    m_pt = m[:, cls_num:, :]
    if m_pt.shape[1] < 2:
        return x, size

    parity_even = (cls_num % 2 == 0)
    if parity_even:
        a, b = m_pt[..., ::2, :], m_pt[..., 1::2, :]
    else:
        b, a = m_pt[..., ::2, :], m_pt[..., 1::2, :]

    Ta, Tb = a.shape[1], b.shape[1]

    if Ta == 0 or Tb == 0:
        return x, size

    # pair selection scores (cosine / tau_pair)
    scores = (a @ b.transpose(-1, -2)) / max(tau_pair, 1e-8)  # (B, Ta, Tb)
    tau_mix = float(tau_mix if (tau_mix is not None) else tau_pair)

    unm_idx, src_idx, topk_idx, topk_w, r_eff = _soft_topk_indices(
        scores, r=r, k=k, tau_pair=tau_pair, tau_mix=tau_mix
    )
    if r_eff == 0:
        return x, size
    
    # --- 안전 가드(디버그시 유용) ---
    if __debug__:
        # 모든 인덱스가 합법 범위인지 확인
        assert topk_idx.max().item() < Tb and topk_idx.min().item() >= 0, \
            f"topk_idx out of range: Tb={Tb}, min={topk_idx.min().item()}, max={topk_idx.max().item()}"
        assert src_idx.max().item() < Ta and src_idx.min().item() >= 0, \
            f"src_idx out of range: Ta={Ta}, min={src_idx.min().item()}, max={src_idx.max().item()}"
        assert unm_idx.max().item() < Ta and unm_idx.min().item() >= 0, \
            f"unm_idx out of range: Ta={Ta}, min={unm_idx.min().item()}, max={unm_idx.max().item()}"

    try:
        import torch.distributed as dist
        is_rank0 = (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0
    except Exception:
        is_rank0 = True

    if is_rank0:
        with torch.no_grad():
            Bdbg = topk_w.size(0)
            # 샤프니스: 각 (row)에서 top-k 중 최대 가중치
            w_max = topk_w.max(dim=-1).values          # (B, r)
            # 엔트로피: 가중치 분산(높을수록 soft)
            ent = -(topk_w.clamp_min(1e-8) * topk_w.clamp_min(1e-8).log()).sum(-1)  # (B, r)
            # coverage: 서로 다른 dst 개수
            Tb = scores.size(-1)

            # ✅ 리스트 내 int → Tensor로 변환하여 stack
            uniq_dst = torch.tensor(
                [topk_idx[b].unique().numel() for b in range(Bdbg)],
                device=topk_idx.device,
                dtype=torch.float32,
            )  # (B,)

            # collision: dst별로 몇 개의 src가 몰렸는지 평균(근사치)
            coll_approx = (topk_idx.numel() / max(Bdbg, 1)) / (uniq_dst + 1e-8)

            print(
                f"[softkDBG] Ta={Ta} Tb={Tb} r_eff={r_eff} k={k} "
                f"tau_pair={tau_pair:.3f} tau_mix={tau_mix:.3f} | "
                f"w_max_mean={w_max.mean().item():.3f} p95={w_max.quantile(0.95).item():.3f} "
                f"entropy_mean={ent.mean().item():.3f} "
                f"unique_dst_mean={uniq_dst.mean().item():.1f} "
                f"coll_approx_mean={coll_approx.mean().item():.2f}"
            )

    merge_fn = build_softk_merge_from_indices(
        cls_num=cls_num,
        unm_idx=unm_idx, src_idx=src_idx,
        topk_dst_idx=topk_idx, topk_w=topk_w,
        parity_even=parity_even,   # <- 중요
    )

    # wavg pipeline (SUM space → ÷size) with conservation logging
    x_out, size_out = merge_wavg(merge_fn, x, size=size, tag=tag)
    return x_out, size_out



def _match_indices_for_bipartite(metric: torch.Tensor, cls_num: int):
    """
    안전한 인덱스 계산 유틸.
    metric: (B, T, C)
    return: (edge_idx, node_idx, parity_even, r_max) 또는 None
    """
    B, T, C = metric.shape
    if T - cls_num < 2:
        return None
    metric = F.normalize(metric, dim=-1)

    # a/b로 번갈아 쪼개기
    metric_pt = metric[:, cls_num:, :]
    if metric_pt.shape[1] < 2:
        return None
    parity_even = (cls_num % 2 == 0)
    a = metric_pt[..., ::2, :]
    b = metric_pt[..., 1::2, :]
    if not parity_even:
        a, b = b, a

    Ta = a.shape[1]
    Tb = b.shape[1]
    if Ta == 0 or Tb == 0:
        return None

    scores = a @ b.transpose(-1, -2)  # (B, Ta, Tb)
    node_max, node_idx = scores.max(dim=-1)      # (B, Ta)
    edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]  # (B, Ta, 1)

    r_max = int(min(Ta, Tb))
    return edge_idx, node_idx, parity_even, r_max


# --------------------------------------------------------
# 공통: 인덱스 집합 → merge 콜백 빌더
#   - 실제 병합은 scatter_reduce로 수행
#   - mode="sum"으로 호출해 SUM 공간에서 누적 후, 바깥에서 ÷size
# --------------------------------------------------------
def build_merge_from_indices(
    *,
    cls_num: int,
    unm_idx: torch.Tensor,   # (B, Ta-r, 1)
    src_idx: torch.Tensor,   # (B, r, 1)
    dst_idx: torch.Tensor,   # (B, r) or (B, r, 1)
    parity_even: bool,
) -> Callable:
    """
    주어진 인덱스(unm, src->dst, parity)에 따라 x를 병합하는 merge 콜백을 생성.
    x: (B, T, C)
    mode: "sum"|"mean"|... (scatter_reduce reduce 인자)
    """
    def merge(x: torch.Tensor, mode: str = "sum") -> torch.Tensor:
        x_cls = x[..., :cls_num, :]
        x_pt  = x[..., cls_num:, :]

        if parity_even:
            a, b = x_pt[..., ::2, :], x_pt[..., 1::2, :]
        else:
            b, a = x_pt[..., ::2, :], x_pt[..., 1::2, :]

        B, Ta, C = a.shape
        # gather
        unm = a.gather(dim=-2, index=unm_idx.expand(B, unm_idx.shape[1], C))  # (B, Ta-r, C)
        src = a.gather(dim=-2, index=src_idx.expand(B, src_idx.shape[1], C))  # (B, r, C)
        dst = b.clone()                                                        # (B, Tb, C)

        if dst_idx.dim() == 3:
            didx = dst_idx
        else:
            didx = dst_idx[..., None]  # (B, r, 1)

        # scatter-reduce로 src를 dst에 누적
        dst = dst.scatter_reduce(-2, didx.expand(B, src.shape[1], C), src, reduce=mode)

        # 재조립: cls + unm + dst
        return torch.cat([x_cls, unm, dst], dim=1)

    return merge


# --------------------------------------------------------
# 공통: wavg (SUM→÷size) + 보존도 로깅
# --------------------------------------------------------
def merge_wavg(
    merge: Callable, x: torch.Tensor, size: torch.Tensor = None, tag: str = ""
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies the merge function by taking a weighted average based on token size.
    Returns the merged tensor and the new token sizes.
    """
    if size is None:
        size = torch.ones_like(x[..., 0, None])

    # ---- conservation BEFORE (sum of values weighted by size) ----
    s_before = (x * size).sum().detach()

    # ---- do the merges in SUM space (before averaging) ----
    x_sum = merge(x * size, mode="sum")      # merged numerator
    size_new = merge(size, mode="sum")       # merged denominator

    # ---- conservation AFTER in SUM space ----
    s_after = x_sum.sum().detach()

    # rank0 에서만 찍기 (DDP 호환)
    try:
        import torch.distributed as dist
        is_rank0 = (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0
    except Exception:
        is_rank0 = True

    if is_rank0:
        diff = (s_after - s_before).abs()
        print(f"[CONS][{tag}] sum_before={s_before.item():.6e}  "
              f"sum_after={s_after.item():.6e}  diff={diff.item():.6e}  "
              f"| x_in={tuple(x.shape)} -> x_sum={tuple(x_sum.shape)} -> size_new={tuple(size_new.shape)}")

        # 수치오류 감지
        if torch.isnan(x_sum).any() or torch.isinf(x_sum).any() or torch.isnan(size_new).any() or torch.isinf(size_new).any():
            print(f"[CONS][{tag}] WARNING: NaN/Inf detected in merged tensors!")

    # ---- 최종 평균으로 되돌리기 ----
    eps = 1e-12  # divide-by-zero 방지
    x_out = x_sum / (size_new + eps)
    return x_out, size_new


# --------------------------------------------------------
# 원본 bipartite 매칭 (값 병합은 밖에서 wavg가 처리)
#  - 기존 흐름 유지: 여기의 merge는 여전히 scatter_reduce 기반
# --------------------------------------------------------
def bipartite_soft_matching(
    metric: torch.Tensor,
    r: int,
    cls_num: int,
    r_f: int
) -> Tuple[Callable, Callable]:

    with torch.no_grad():
        T = metric.shape[1]
        n_patch = max(T - cls_num, 0)
        if r <= 0 or n_patch < 2:
            return do_nothing, do_nothing
        # r은 반드시 패치 짝(2개 단위) 이하로
        r = int(min(int(r), n_patch // 2))
        if r <= 0:
            return do_nothing, do_nothing

    metric_cls = metric[:, :cls_num, :]
    metric = metric[:, cls_num:, :]

    with torch.no_grad():
        metric = metric / metric.norm(dim=-1, keepdim=True)
        if cls_num % 2 == 0:
            a, b = metric[..., ::2, :], metric[..., 1::2, :]
        else:
            a, b = metric[..., 1::2, :], metric[..., ::2, :]
        scores = a @ b.transpose(-1, -2)

        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

        unm_idx = edge_idx[..., r:, :]  # Unmerged Tokens
        src_idx = edge_idx[..., :r, :]  # Merged Tokens
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

        unm_idx = unm_idx.sort(dim=1)[0]

    # 이 merge는 wavg에서 mode="sum"으로 호출되어 SUM 공간 병합을 수행
    def merge(x: torch.Tensor, mode="mean") -> torch.Tensor:
        x_cls = x[..., :cls_num, :]
        x_patch = x[..., cls_num:, :]
        if cls_num % 2 == 0:
            src, dst = x_patch[..., ::2, :], x_patch[..., 1::2, :]
        else:
            dst, src = x_patch[..., ::2, :], x_patch[..., 1::2, :]
        n, t1, c = src.shape
        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src, reduce=mode)

        return torch.cat([x_cls, unm, dst], dim=1)

    return merge, None


# --------------------------------------------------------
# ATTENTION 버전: “인덱스 선택만 attn으로” + “병합은 wavg 경로” (SUM→÷size)
#   - 흐름을 wavg와 동일하게 맞춤
#   - 보존도 로깅은 merge_wavg(tag="wattn")가 담당
# --------------------------------------------------------
def merge_wattn(
    *,
    merge,             # (미사용) 호환성 유지용
    merge_unused,
    metric: torch.Tensor,  # (B, T, C)
    x: torch.Tensor,       # (B, T, C)
    cls_num: int,
    r: int,
    tau: float,
    size: torch.Tensor,    # (B, T, 1)
    tag: str = "wattn",
) -> Tuple[torch.Tensor, torch.Tensor]:

    B, T, C = x.shape
    if size is None:
        size = torch.ones_like(x[..., 0:1])

    # 스킵 가드
    n_patch = T - int(cls_num)
    if r <= 0 or n_patch < 2:
        return x, size

    # 1) attn 점수로 “인덱스 매칭”만 계산 (짝 선택에만 사용; 병합 가중에는 사용 안 함)
    with torch.no_grad():
        if metric is None or metric.shape != x.shape:
            metric = x.detach()
        m = F.normalize(metric, dim=-1)
        m_pt = m[:, cls_num:, :]
        if m_pt.shape[1] < 2:
            return x, size

        parity_even = (cls_num % 2 == 0)
        if parity_even:
            a, b = m_pt[..., ::2, :], m_pt[..., 1::2, :]
        else:
            b, a = m_pt[..., ::2, :], m_pt[..., 1::2, :]

        Ta, Tb = a.shape[1], b.shape[1]
        if Ta == 0 or Tb == 0:
            return x, size

        # attn 점수 (cosine / tau) → 최고 응답 쌍 선택
        scores = (a @ b.transpose(-1, -2)) / max(tau, 1e-8)  # (B, Ta, Tb)
        node_max, node_idx = scores.max(dim=-1)              # (B, Ta)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]  # (B, Ta, 1)

        r_max = int(min(Ta, Tb))
        r = int(min(max(r, 0), r_max))
        if r == 0:
            return x, size

        unm_idx = edge_idx[..., r:, :]
        src_idx = edge_idx[..., :r, :]
        dst_idx = node_idx[..., None].gather(-2, src_idx)
        # 순서 안정화(옵션)
        unm_idx = unm_idx.sort(dim=1)[0]

    # 2) 인덱스로 merge 콜백 생성
    merge_fn = build_merge_from_indices(
        cls_num=cls_num,
        unm_idx=unm_idx,
        src_idx=src_idx,
        dst_idx=dst_idx,
        parity_even=parity_even,
    )

    # 3) 공통 경로: wavg 로 SUM 누적 후 ÷size (보존도 로그 포함)
    x_out, size_out = merge_wavg(merge_fn, x, size=size, tag=tag)
    return x_out, size_out


# --------------------------------------------------------
# (선택) 값-레벨의 pairwise attn 머지는 유지 가능하나,
#        현재 통일 흐름에서는 사용하지 않는 것을 권장.
#        필요시 기존 호출부 그대로 두어도 동작에 문제는 없음.
# --------------------------------------------------------
def merge_attn_pairwise(
    x: torch.Tensor,
    cls_num: int,
    unm_idx: torch.Tensor,
    src_idx: torch.Tensor,
    dst_idx: torch.Tensor,
    parity_even: bool,
    tau: float = 0.07,
    track_size: torch.Tensor | None = None,
):
    """
    (원본 유지) attention으로 (dst, src) 2토큰을 가중 결합.
    통일된 wavg 파이프라인을 쓰려면 본 함수를 사용하지 말고,
    인덱스→build_merge_from_indices→merge_wavg 경로를 권장.
    """
    if unm_idx is None:
        # r<=0 케이스
        return x, track_size

    x_cls = x[..., :cls_num, :]
    x_patch = x[..., cls_num:, :]

    # even/odd split (기존 bipartite와 일관)
    if parity_even:
        a, b = x_patch[..., ::2, :], x_patch[..., 1::2, :]
    else:
        b, a = x_patch[..., ::2, :], x_patch[..., 1::2, :]

    B, Ta, C = a.shape

    # gather
    unm = a.gather(dim=-2, index=unm_idx.expand(B, unm_idx.shape[1], C))  # (B, Ta-r, C)
    src = a.gather(dim=-2, index=src_idx.expand(B, src_idx.shape[1], C))  # (B, r, C)
    dst = b.gather(dim=-2, index=dst_idx.expand(B, dst_idx.shape[1], C))  # (B, r, C)

    # attn: q=dst, k=[dst,src] (2개), v=[dst,src]
    q = F.normalize(dst, dim=-1)
    k_dst = F.normalize(dst, dim=-1)
    k_src = F.normalize(src, dim=-1)

    sim = torch.stack([
        (q * k_dst).sum(dim=-1),
        (q * k_src).sum(dim=-1),
    ], dim=-1) / max(1e-8, tau)
    w = F.softmax(sim, dim=-1)  # (B,r,2)
    w_dst = w[..., 0:1]         # (B,r,1)
    w_src = w[..., 1:2]         # (B,r,1)

    merged = w_dst * dst + w_src * src  # (B,r,C)

    out = torch.cat([x_cls, unm, merged], dim=1)  # (B, cls + (Ta-r) + r, C)

    new_size = None
    if track_size is not None:
        s_cls = track_size[..., :cls_num, :]
        s_patch = track_size[..., cls_num:, :]
        if parity_even:
            sa, sb = s_patch[..., ::2, :], s_patch[..., 1::2, :]
        else:
            sb, sa = s_patch[..., ::2, :], s_patch[..., 1::2, :]

        s_unm = sa.gather(dim=-2, index=unm_idx.expand(B, unm_idx.shape[1], 1))
        s_src = sa.gather(dim=-2, index=src_idx.expand(B, src_idx.shape[1], 1))
        s_dst = sb.gather(dim=-2, index=dst_idx.expand(B, dst_idx.shape[1], 1))

        s_merged = w_dst * s_dst + w_src * s_src
        new_size = torch.cat([s_cls, s_unm, s_merged], dim=1)

    return out, new_size


def kth_bipartite_soft_matching(
    metric: torch.Tensor, k: int
) -> Tuple[Callable, Callable]:
    """
    Applies ToMe with the two sets as (every kth element, the rest).
    If n is the number of tokens, resulting number of tokens will be n // z.

    Input size is [batch, tokens, channels].
    z indicates the stride for the first set.
    z = 2 is equivalent to regular bipartite_soft_matching with r = 0.5 * N
    """
    if k <= 1:
        return do_nothing, do_nothing

    def split(x):
        t_rnd = (x.shape[1] // k) * k
        x = x[:, :t_rnd, :].view(x.shape[0], -1, k, x.shape[2])
        a, b = (
            x[:, :, : (k - 1), :].contiguous().view(x.shape[0], -1, x.shape[-1]),
            x[:, :, (k - 1), :],
        )
        return a, b

    with torch.no_grad():
        metric = metric / metric.norm(dim=-1, keepdim=True)
        a, b = split(metric)
        r = a.shape[1]
        scores = a @ b.transpose(-1, -2)

        _, dst_idx = scores.max(dim=-1)
        dst_idx = dst_idx[..., None]

    def merge(x: torch.Tensor, mode="mean") -> torch.Tensor:
        src, dst = split(x)
        n, _, c = src.shape
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src, reduce=mode)

        return dst

    def unmerge(x: torch.Tensor) -> torch.Tensor:
        n, _, c = x.shape
        dst = x

        src = dst.gather(dim=-2, index=dst_idx.expand(n, r, c)).to(x.dtype)

        src = src.view(n, -1, (k - 1), c)
        dst = dst.view(n, -1, 1, c)

        out = torch.cat([src, dst], dim=-2)
        out = out.contiguous().view(n, -1, c)

        return out

    return merge, unmerge


def random_bipartite_soft_matching(
    metric: torch.Tensor, r: int
) -> Tuple[Callable, Callable]:
    """
    Applies ToMe with the two sets as (r chosen randomly, the rest).
    Input size is [batch, tokens, channels].

    This will reduce the number of tokens by r.
    """
    if r <= 0:
        return do_nothing, do_nothing

    with torch.no_grad():
        B, N, _ = metric.shape
        rand_idx = torch.rand(B, N, 1, device=metric.device).argsort(dim=1)

        a_idx = rand_idx[:, :r, :]
        b_idx = rand_idx[:, r:, :]

        def split(x):
            C = x.shape[-1]
            a = x.gather(dim=1, index=a_idx.expand(B, r, C))
            b = x.gather(dim=1, index=b_idx.expand(B, N - r, C))
            return a, b

        metric = metric / metric.norm(dim=-1, keepdim=True)
        a, b = split(metric)
        scores = a @ b.transpose(-1, -2)

        _, dst_idx = scores.max(dim=-1)
        dst_idx = dst_idx[..., None]

    def merge(x: torch.Tensor, mode="mean") -> torch.Tensor:
        src, dst = split(x)
        C = src.shape[-1]
        dst = dst.scatter_reduce(-2, dst_idx.expand(B, r, C), src, reduce=mode)

        return dst

    def unmerge(x: torch.Tensor) -> torch.Tensor:
        C = x.shape[-1]
        dst = x
        src = dst.gather(dim=-2, index=dst_idx.expand(B, r, C))

        out = torch.zeros(B, N, C, device=x.device, dtype=x.dtype)

        out.scatter_(dim=-2, index=a_idx.expand(B, r, C), src=src)
        out.scatter_(dim=-2, index=b_idx.expand(B, N - r, C), src=dst)

        return out

    return merge, unmerge


def merge_source(
    merge: Callable, x: torch.Tensor, source: torch.Tensor = None
) -> torch.Tensor:
    """
    For source tracking. Source is an adjacency matrix between the initial tokens and final merged groups.
    x is used to find out how many tokens there are in case the source is None.
    """
    if source is None:
        n, t, _ = x.shape
        source = torch.eye(t, device=x.device)[None, ...].expand(n, t, t)

    source = merge(source, mode="amax")
    return source