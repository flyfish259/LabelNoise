import torch
from torch import nn
import torch.nn.functional as F
import pdb
import numpy as np


def cosine_sim(im, s):
    """Cosine similarity between all the image and sentence pairs
    """
    return im.mm(s.t())


class CustomMultiLossLayer(nn.Module):
    """
    Inspired by
    https://openaccess.thecvf.com/content_cvpr_2018/papers/Kendall_Multi-Task_Learning_Using_CVPR_2018_paper.pdf
    """

    def __init__(self, loss_num):
        super(CustomMultiLossLayer, self).__init__()
        self.loss_num = loss_num
        self.log_vars = nn.Parameter(torch.zeros(self.loss_num, ), requires_grad=True)

    def forward(self, loss_list):
        assert len(loss_list) == self.loss_num
        precision = torch.exp(-self.log_vars)
        loss = 0
        for i in range(self.loss_num):
            loss += precision[i] * loss_list[i] + self.log_vars[i]
        return loss


import torch
import torch.nn as nn
import torch.nn.functional as F



import torch
import torch.nn as nn
import torch.nn.functional as F


# class icl_loss(nn.Module):
#     def __init__(
#         self,
#         tau=0.05,
#         ab_weight=0.5,
#         n_view=2,
#         intra_weight=1.0,
#         inversion=False,
#         replay=False,
#         neg_cross_kg=False,
#
#         # regularization
#         reg_weight=0.2,          # lambda
#         teacher_temp=0.1,        # teacher distribution temperature
#         teacher_mode="mutual",   # ["self", "mutual"]
#         teacher_topk=2,          # top-k for teacher distribution
#         conf_thresh=0.0,         # threshold for mutual teacher
#         eps=1e-8
#     ):
#         super(icl_loss, self).__init__()
#         self.tau = tau
#         self.weight = ab_weight
#         self.n_view = n_view
#         self.intra_weight = intra_weight
#         self.inversion = inversion
#         self.replay = replay
#         self.neg_cross_kg = neg_cross_kg
#
#         # new
#         self.reg_weight = reg_weight
#         self.teacher_temp = teacher_temp
#         self.teacher_mode = teacher_mode
#         self.teacher_topk = teacher_topk
#         self.conf_thresh = conf_thresh
#         self.eps = eps
#
#     def softXEnt(self, target, logits, replay=False, neg_cross_kg=False):
#         logprobs = F.log_softmax(logits, dim=1)
#         loss = -(target * logprobs).sum() / logits.shape[0]
#
#         if replay:
#             device = logits.device
#             idx = torch.arange(start=0, end=logprobs.shape[0], dtype=torch.int64, device=device)
#             stg_neg = logits.argmax(dim=1)
#
#             logits_clone = logits.clone()
#             logits_clone[idx, stg_neg] = -1e9
#
#             stg_neg_2 = logits_clone.argmax(dim=1)
#             tmp = idx.eq(stg_neg)
#             neg_idx = stg_neg - stg_neg * tmp + stg_neg_2 * tmp
#             return loss, neg_idx
#
#         return loss
#
#     def kl_reg(self, student_logits, teacher_target):
#         """
#         KL(teacher || student)
#         teacher_target: probability distribution, stop-grad
#         """
#         log_probs = F.log_softmax(student_logits, dim=1)
#         loss = -(teacher_target * log_probs).sum(dim=1).mean()
#         return loss
#
#     def build_self_teacher(self, sim, total_classes):
#         """
#         用当前 cross-view similarity 构造平滑 teacher 分布
#         sim: (B, B), usually unscaled cosine/dot similarity
#         return: teacher_target of shape (B, total_classes)
#         """
#         B = sim.size(0)
#         device = sim.device
#         k = min(self.teacher_topk, B)
#         temp = max(self.teacher_temp, 1e-6)
#
#         topv, topi = torch.topk(sim.detach(), k=k, dim=1)   # (B, k)
#         topw = F.softmax(topv / temp, dim=1)                # (B, k)
#
#         teacher = torch.zeros(B, total_classes, device=device)
#         teacher.scatter_(1, topi, topw)   # only first B columns are cross-view candidates
#         return teacher
#
#     def build_mutual_teacher(self, sim_ab, sim_ba, total_classes_a, total_classes_b):
#         """
#         用互选 top-k 构造 teacher distribution
#         sim_ab: (B, B) left -> right
#         sim_ba: (B, B) right -> left
#         returns:
#             teacher_a: (B, total_classes_a)
#             teacher_b: (B, total_classes_b)
#         """
#         B = sim_ab.size(0)
#         device = sim_ab.device
#         k = min(self.teacher_topk, B)
#         temp = max(self.teacher_temp, 1e-6)
#
#         topv_ab, topi_ab = torch.topk(sim_ab.detach(), k=k, dim=1)   # i -> topk right
#         topv_ba, topi_ba = torch.topk(sim_ba.detach(), k=k, dim=1)   # j -> topk left
#
#         teacher_core_a = torch.zeros(B, B, device=device)
#         teacher_core_b = torch.zeros(B, B, device=device)
#
#         row_idx = torch.arange(B, device=device)
#
#         # build teacher for a
#         for i in range(B):
#             cand_j = topi_ab[i]                     # (k,)
#             reverse_topk = topi_ba[cand_j]         # (k, k)
#             mutual_mask = (reverse_topk == i).any(dim=1)   # (k,)
#
#             # optional confidence threshold
#             if self.conf_thresh > 0:
#                 mutual_mask = mutual_mask & (topv_ab[i] >= self.conf_thresh)
#
#             mutual_j = cand_j[mutual_mask]
#
#             if mutual_j.numel() > 0:
#                 vals = sim_ab[i, mutual_j] / temp
#                 probs = F.softmax(vals, dim=0)
#                 teacher_core_a[i, mutual_j] = probs
#             else:
#                 # fallback to diagonal hard target
#                 teacher_core_a[i, i] = 1.0
#
#         # build teacher for b
#         for j in range(B):
#             cand_i = topi_ba[j]                     # (k,)
#             reverse_topk = topi_ab[cand_i]         # (k, k)
#             mutual_mask = (reverse_topk == j).any(dim=1)
#
#             if self.conf_thresh > 0:
#                 mutual_mask = mutual_mask & (topv_ba[j] >= self.conf_thresh)
#
#             mutual_i = cand_i[mutual_mask]
#
#             if mutual_i.numel() > 0:
#                 vals = sim_ba[j, mutual_i] / temp
#                 probs = F.softmax(vals, dim=0)
#                 teacher_core_b[j, mutual_i] = probs
#             else:
#                 teacher_core_b[j, j] = 1.0
#
#         teacher_a = torch.zeros(B, total_classes_a, device=device)
#         teacher_b = torch.zeros(B, total_classes_b, device=device)
#         teacher_a[:, :B] = teacher_core_a
#         teacher_b[:, :B] = teacher_core_b
#
#         return teacher_a, teacher_b
#
#     def forward(self, emb, train_links, flag, neg_l=None, neg_r=None, norm=True):
#         if norm:
#             emb = F.normalize(emb, dim=1)
#
#         device = emb.device
#
#         zis = emb[train_links[:, 0]]
#         zjs = emb[train_links[:, 1]]
#
#         temperature = self.tau
#         alpha = self.weight
#         batch_size = zis.shape[0]
#
#         hidden1, hidden2 = zis, zjs
#         hidden1_large = hidden1
#         hidden2_large = hidden2
#
#         if neg_l is None:
#             num_classes = batch_size * self.n_view
#             num_classes_2 = num_classes
#         else:
#             num_classes = batch_size * self.n_view + neg_l.shape[0]
#             num_classes_2 = batch_size * self.n_view + neg_r.shape[0]
#
#         # ==========================================
#         # logits
#         # ==========================================
#         LARGE_NUM = 1e9
#         masks = F.one_hot(
#             torch.arange(start=0, end=batch_size, dtype=torch.int64, device=device),
#             num_classes=batch_size
#         ).float()
#
#         logits_aa = torch.matmul(hidden1, hidden1_large.T) / temperature
#         logits_aa = logits_aa - masks * LARGE_NUM
#
#         logits_bb = torch.matmul(hidden2, hidden2_large.T) / temperature
#         logits_bb = logits_bb - masks * LARGE_NUM
#
#         if neg_l is not None:
#             zins = emb[neg_l]
#             zjns = emb[neg_r]
#             logits_ana = torch.matmul(hidden1, zins.T) / temperature
#             logits_bnb = torch.matmul(hidden2, zjns.T) / temperature
#
#         logits_ab = torch.matmul(hidden1, hidden2_large.T) / temperature
#         logits_ba = torch.matmul(hidden2, hidden1_large.T) / temperature
#
#         if self.inversion:
#             logits_a = torch.cat([logits_ab, logits_bb], dim=1)
#             logits_b = torch.cat([logits_ba, logits_aa], dim=1)
#         else:
#             if neg_l is None:
#                 logits_a = torch.cat([logits_ab, logits_aa], dim=1)
#                 logits_b = torch.cat([logits_ba, logits_bb], dim=1)
#             else:
#                 logits_a = torch.cat([logits_ab, logits_aa, logits_ana], dim=1)
#                 logits_b = torch.cat([logits_ba, logits_bb, logits_bnb], dim=1)
#
#         # ==========================================
#         # original hard labels
#         # ==========================================
#         if flag == 0:
#             labels_a = F.one_hot(
#                 torch.arange(batch_size, dtype=torch.int64, device=device),
#                 num_classes=num_classes
#             ).float()
#
#             if neg_l is not None:
#                 labels_b = F.one_hot(
#                     torch.arange(batch_size, dtype=torch.int64, device=device),
#                     num_classes=num_classes_2
#                 ).float()
#             else:
#                 labels_b = labels_a
#
#         elif flag == 1:
#             # 这里仍然保留原始 one-hot 主损失
#             labels_a = F.one_hot(
#                 torch.arange(batch_size, dtype=torch.int64, device=device),
#                 num_classes=num_classes
#             ).float()
#
#             if neg_l is not None:
#                 labels_b = F.one_hot(
#                     torch.arange(batch_size, dtype=torch.int64, device=device),
#                     num_classes=num_classes_2
#                 ).float()
#             else:
#                 labels_b = labels_a
#         else:
#             raise ValueError(f"Unsupported flag: {flag}")
#
#         # ==========================================
#         # base icl loss
#         # ==========================================
#         if self.replay:
#             loss_a, a_neg_idx = self.softXEnt(labels_a, logits_a, replay=True, neg_cross_kg=self.neg_cross_kg)
#             loss_b, b_neg_idx = self.softXEnt(labels_b, logits_b, replay=True, neg_cross_kg=self.neg_cross_kg)
#         else:
#             loss_a = self.softXEnt(labels_a, logits_a)
#             loss_b = self.softXEnt(labels_b, logits_b)
#
#         base_loss = alpha * loss_a + (1 - alpha) * loss_b
#
#         # ==========================================
#         # regularization for flag == 1
#         # ==========================================
#         if flag == 1 and self.reg_weight > 0:
#             # use unscaled sim to build teacher
#             sim_ab = torch.matmul(hidden1, hidden2_large.T)   # (B, B)
#             sim_ba = torch.matmul(hidden2, hidden1_large.T)   # (B, B)
#
#             if self.teacher_mode == "self":
#                 teacher_a = self.build_self_teacher(sim_ab, logits_a.size(1))
#                 teacher_b = self.build_self_teacher(sim_ba, logits_b.size(1))
#             elif self.teacher_mode == "mutual":
#                 teacher_a, teacher_b = self.build_mutual_teacher(
#                     sim_ab=sim_ab,
#                     sim_ba=sim_ba,
#                     total_classes_a=logits_a.size(1),
#                     total_classes_b=logits_b.size(1)
#                 )
#             else:
#                 raise ValueError(f"Unsupported teacher_mode: {self.teacher_mode}")
#
#             reg_a = self.kl_reg(logits_a, teacher_a.detach())
#             reg_b = self.kl_reg(logits_b, teacher_b.detach())
#             reg_loss = alpha * reg_a + (1 - alpha) * reg_b
#
#             total_loss = base_loss + self.reg_weight * reg_loss
#         else:
#             total_loss = base_loss
#
#         # ==========================================
#         # return
#         # ==========================================
#         if self.replay:
#             if neg_l is not None:
#                 a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0], neg_l]).to(device)
#                 b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1], neg_r]).to(device)
#             else:
#                 a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0]]).to(device)
#                 b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1]]).to(device)
#
#             a_neg = a_ea_cand[a_neg_idx]
#             b_neg = b_ea_cand[b_neg_idx]
#             return total_loss, a_neg, b_neg
#
#         return total_loss

# class icl_loss(nn.Module):
#
#     def __init__(self, tau=0.05, ab_weight=0.5, n_view=2, intra_weight=1.0,
#                  inversion=False, replay=False, neg_cross_kg=False,
#                  soft_alpha=0.5, pos_topk=3, neg_topk=5, neg_weight=0.05,
#                  mutual_weight=1.0, conf_thresh=0.0, fallback_to_hard=True):
#         super(icl_loss, self).__init__()
#         self.tau = tau
#         self.weight = ab_weight
#         self.n_view = n_view
#         self.intra_weight = intra_weight
#         self.inversion = inversion
#         self.replay = replay
#         self.neg_cross_kg = neg_cross_kg
#
#         self.soft_alpha = soft_alpha
#         self.pos_topk = pos_topk
#         self.neg_topk = neg_topk
#         self.neg_weight = neg_weight
#
#         # 互选/伪标签相关
#         self.mutual_weight = mutual_weight
#         self.conf_thresh = conf_thresh
#         self.fallback_to_hard = fallback_to_hard
#
#     def softXEnt(self, target, logits, replay=False, neg_cross_kg=False):
#         logprobs = F.log_softmax(logits, dim=1)
#         loss = -(target * logprobs).sum() / logits.shape[0]
#
#         if replay:
#             device = logits.device
#             idx = torch.arange(start=0, end=logprobs.shape[0], dtype=torch.int64, device=device)
#             stg_neg = logits.argmax(dim=1)
#
#             logits_clone = logits.clone()
#             logits_clone[idx, stg_neg] = -1e9
#
#             stg_neg_2 = logits_clone.argmax(dim=1)
#             tmp = idx.eq(stg_neg)
#             neg_idx = stg_neg - stg_neg * tmp + stg_neg_2 * tmp
#             return loss, neg_idx
#
#         return loss
#
#     def weighted_softXEnt(self, target, logits, sample_weight=None):
#         """
#         target: [B, C]
#         logits: [B, C]
#         sample_weight: [B] or None
#         """
#         logprobs = F.log_softmax(logits, dim=1)
#         per_sample_loss = -(target * logprobs).sum(dim=1)  # [B]
#
#         if sample_weight is not None:
#             sample_weight = sample_weight.detach()
#             # 防止权重整体过小或过大
#             sample_weight = sample_weight / (sample_weight.mean() + 1e-12)
#             loss = (per_sample_loss * sample_weight).mean()
#         else:
#             loss = per_sample_loss.mean()
#
#         return loss
#
#     def _build_hard_labels(self, batch_size, device, num_classes_a, num_classes_b=None):
#         labels_a = F.one_hot(
#             torch.arange(batch_size, dtype=torch.int64, device=device),
#             num_classes=num_classes_a
#         ).float()
#
#         if num_classes_b is None:
#             labels_b = labels_a
#         else:
#             labels_b = F.one_hot(
#                 torch.arange(batch_size, dtype=torch.int64, device=device),
#                 num_classes=num_classes_b
#             ).float()
#         return labels_a, labels_b
#
#     def _build_mixup_logits(self, query, cand, self_neg_logits, extra_neg_logits=None):
#         """
#         query: [B, D]
#         cand:  [B, D]
#         self_neg_logits: [B, B]，例如 logits_aa / logits_bb
#         extra_neg_logits: [B, M] or None，例如 logits_ana / logits_bnb
#
#         返回:
#             logits: [B, 1 + B + B (+ M)]
#                 第0列是 mixup prototype positive
#                 后面依次是 cross negatives / intra negatives / extra negatives
#             labels: [B, 1 + B + B (+ M)]，第0列为1
#             conf:   [B]
#         """
#         device = query.device
#         batch_size = query.size(0)
#         tau = self.tau
#         LARGE_NUM = 1e9
#
#         # query 对 cand 的相似度（未除温度）
#         sim = torch.matmul(query, cand.t())  # [B, B]
#
#         # 取 topk 候选
#         topk = min(self.pos_topk, cand.size(0))
#         topv, topi = torch.topk(sim, k=topk, dim=1)  # [B, K], [B, K]
#
#         # topk 权重
#         mix_w = F.softmax(topv / tau, dim=1)  # [B, K]
#
#         # 混合 topk embedding 作为 prototype
#         top_emb = cand[topi]  # [B, K, D]
#         proto = (mix_w.unsqueeze(-1) * top_emb).sum(dim=1)  # [B, D]
#         proto = F.normalize(proto, dim=1)
#
#         # 正样本 logit
#         pos_logit = torch.sum(query * proto, dim=1, keepdim=True) / tau  # [B, 1]
#
#         # cross negatives：cand 全部，但把 topk mask 掉
#         neg_cross = sim / tau  # [B, B]
#         topk_mask = torch.zeros((batch_size, cand.size(0)), dtype=torch.bool, device=device)
#         topk_mask.scatter_(1, topi, True)
#         neg_cross = neg_cross.masked_fill(topk_mask, -LARGE_NUM)
#
#         # 拼接 logits
#         parts = [pos_logit, neg_cross, self_neg_logits]
#         if extra_neg_logits is not None:
#             parts.append(extra_neg_logits)
#         logits = torch.cat(parts, dim=1)
#
#         # labels：第0列就是正样本
#         labels = torch.zeros_like(logits)
#         labels[:, 0] = 1.0
#
#         # 置信度：这里用 top1 在 topk 中的权重
#         conf = mix_w[:, 0]
#
#         return logits, labels, conf
#
#     def _fallback_hard_branch(self, batch_size, device, neg_l, logits_ab, logits_ba, logits_aa, logits_bb, logits_ana=None, logits_bnb=None):
#         """
#         回退到原始硬标签分支
#         """
#         if neg_l is None:
#             num_classes = batch_size * self.n_view
#             labels_a, labels_b = self._build_hard_labels(
#                 batch_size=batch_size,
#                 device=device,
#                 num_classes_a=num_classes,
#                 num_classes_b=None
#             )
#             logits_a = torch.cat([logits_ab, logits_aa], dim=1)
#             logits_b = torch.cat([logits_ba, logits_bb], dim=1)
#         else:
#             num_classes = batch_size * self.n_view + neg_l.shape[0]
#             num_classes_2 = batch_size * self.n_view + neg_l.shape[0]
#             labels_a, labels_b = self._build_hard_labels(
#                 batch_size=batch_size,
#                 device=device,
#                 num_classes_a=num_classes,
#                 num_classes_b=num_classes_2
#             )
#             logits_a = torch.cat([logits_ab, logits_aa, logits_ana], dim=1)
#             logits_b = torch.cat([logits_ba, logits_bb, logits_bnb], dim=1)
#
#         return logits_a, logits_b, labels_a, labels_b
#
#     def forward(self, emb, train_links, flag, neg_l=None, neg_r=None, norm=True):
#         if norm:
#             emb = F.normalize(emb, dim=1)
#
#         device = emb.device
#
#         zis = emb[train_links[:, 0]]
#         zjs = emb[train_links[:, 1]]
#
#         temperature = self.tau
#         alpha = self.weight
#         batch_size = zis.shape[0]
#
#         hidden1, hidden2 = zis, zjs
#         hidden1_large = hidden1
#         hidden2_large = hidden2
#
#         if neg_l is None:
#             num_classes = batch_size * self.n_view
#             num_classes_2 = num_classes
#         else:
#             num_classes = batch_size * self.n_view + neg_l.shape[0]
#             num_classes_2 = batch_size * self.n_view + neg_r.shape[0]
#
#         # ==========================================
#         # Logits
#         # ==========================================
#         LARGE_NUM = 1e9
#         masks = F.one_hot(
#             torch.arange(start=0, end=batch_size, dtype=torch.int64, device=device),
#             num_classes=batch_size
#         ).float()
#
#         logits_aa = torch.matmul(hidden1, torch.transpose(hidden1_large, 0, 1)) / temperature
#         logits_aa = logits_aa - masks * LARGE_NUM
#
#         logits_bb = torch.matmul(hidden2, torch.transpose(hidden2_large, 0, 1)) / temperature
#         logits_bb = logits_bb - masks * LARGE_NUM
#
#         logits_ana, logits_bnb = None, None
#         if neg_l is not None:
#             zins = emb[neg_l]
#             zjns = emb[neg_r]
#             logits_ana = torch.matmul(hidden1, torch.transpose(zins, 0, 1)) / temperature
#             logits_bnb = torch.matmul(hidden2, torch.transpose(zjns, 0, 1)) / temperature
#
#         logits_ab = torch.matmul(hidden1, torch.transpose(hidden2_large, 0, 1)) / temperature
#         logits_ba = torch.matmul(hidden2, torch.transpose(hidden1_large, 0, 1)) / temperature
#
#         if self.inversion:
#             logits_a_hard = torch.cat([logits_ab, logits_bb], dim=1)
#             logits_b_hard = torch.cat([logits_ba, logits_aa], dim=1)
#         else:
#             if neg_l is None:
#                 logits_a_hard = torch.cat([logits_ab, logits_aa], dim=1)
#                 logits_b_hard = torch.cat([logits_ba, logits_bb], dim=1)
#             else:
#                 logits_a_hard = torch.cat([logits_ab, logits_aa, logits_ana], dim=1)
#                 logits_b_hard = torch.cat([logits_ba, logits_bb, logits_bnb], dim=1)
#
#         # ==========================================
#         # 根据 flag 决定 target
#         # ==========================================
#         if flag == 0:
#             # 原始硬标签
#             labels_a = F.one_hot(
#                 torch.arange(batch_size, dtype=torch.int64, device=device),
#                 num_classes=num_classes
#             ).float()
#
#             if neg_l is not None:
#                 labels_b = F.one_hot(
#                     torch.arange(batch_size, dtype=torch.int64, device=device),
#                     num_classes=num_classes_2
#                 ).float()
#             else:
#                 labels_b = labels_a
#
#             logits_a = logits_a_hard
#             logits_b = logits_b_hard
#
#             conf_a = None
#             conf_b = None
#
#         elif flag == 1:
#             # ==========================================
#             # top-k mixup pseudo positive
#             # 不再使用 batch 对角位置作为正样本
#             # ==========================================
#             extra_a = logits_ana if neg_l is not None else None
#             extra_b = logits_bnb if neg_l is not None else None
#
#             logits_a, labels_a, conf_a = self._build_mixup_logits(
#                 query=hidden1,
#                 cand=hidden2_large,
#                 self_neg_logits=logits_aa,
#                 extra_neg_logits=extra_a
#             )
#
#             logits_b, labels_b, conf_b = self._build_mixup_logits(
#                 query=hidden2,
#                 cand=hidden1_large,
#                 self_neg_logits=logits_bb,
#                 extra_neg_logits=extra_b
#             )
#
#
#         else:
#             raise ValueError("flag must be 0 or 1")
#
#         # ==========================================
#         # 损失计算
#         # ==========================================
#         if self.replay:
#             if flag == 0:
#                 loss_a, a_neg_idx = self.softXEnt(labels_a, logits_a, replay=True, neg_cross_kg=self.neg_cross_kg)
#                 loss_b, b_neg_idx = self.softXEnt(labels_b, logits_b, replay=True, neg_cross_kg=self.neg_cross_kg)
#             else:
#                 # replay 分支下，flag=1 暂时不建议返回伪标签的 replay 负样本
#                 loss_a = self.weighted_softXEnt(labels_a, logits_a, sample_weight=conf_a)
#                 loss_b = self.weighted_softXEnt(labels_b, logits_b, sample_weight=conf_b)
#                 return alpha * loss_a + (1 - alpha) * loss_b, None, None
#
#             if neg_l is not None:
#                 a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0], neg_l]).to(device)
#                 b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1], neg_r]).to(device)
#             else:
#                 a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0]]).to(device)
#                 b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1]]).to(device)
#
#             a_neg = a_ea_cand[a_neg_idx]
#             b_neg = b_ea_cand[b_neg_idx]
#             return alpha * loss_a + (1 - alpha) * loss_b, a_neg, b_neg
#
#         else:
#             if flag == 0:
#                 loss_a = self.softXEnt(labels_a, logits_a)
#                 loss_b = self.softXEnt(labels_b, logits_b)
#             else:
#                 loss_a = self.softXEnt(labels_a, logits_a)
#                 loss_b = self.softXEnt(labels_b, logits_b)
#
#             return alpha * loss_a + (1 - alpha) * loss_b

class iclm_loss(nn.Module):

    def __init__(self, tau=0.05, ab_weight=0.5, n_view=2, intra_weight=1.0, inversion=False, replay=False,
                 neg_cross_kg=False, robust_ce_q=0.7, robust_ce_mix=0.5):
        super(iclm_loss, self).__init__()
        self.tau = tau
        self.sim = cosine_sim
        self.weight = ab_weight  # the factor of a->b and b<-a
        self.n_view = n_view
        self.intra_weight = intra_weight  # the factor of aa and bb
        self.inversion = inversion
        self.replay = replay
        self.neg_cross_kg = neg_cross_kg
        self.robust_ce_q = robust_ce_q
        self.robust_ce_mix = robust_ce_mix

    def softXEnt(self, target, logits, replay=False, neg_cross_kg=False):
        # torch.Size([2239, 4478])

        logprobs = F.log_softmax(logits, dim=1)
        loss = -(target * logprobs).sum() / logits.shape[0]
        if replay:
            logits = logits
            idx = torch.arange(start=0, end=logprobs.shape[0], dtype=torch.int64).cuda()
            stg_neg = logits.argmax(dim=1)
            new_value = torch.zeros(logprobs.shape[0]).cuda()
            index = (
                idx,
                stg_neg,
            )
            logits = logits.index_put(index, new_value)
            stg_neg_2 = logits.argmax(dim=1)
            tmp = idx.eq_(stg_neg)
            neg_idx = stg_neg - stg_neg * tmp + stg_neg_2 * tmp
            return loss, neg_idx

        return loss

    # train_links[:, 0]: shape: (2239,)
    # array([11303,  2910,  2072, ..., 10504, 13555,  8416], dtype=int32)

    def forward(self, emb, train_links, neg_l=None, neg_r=None, norm=True):
        if norm:
            emb = F.normalize(emb, dim=1)
        num_ent = emb.shape[0]
        # Get (normalized) hidden1 and hidden2.
        zis = emb[train_links[:, 0]]
        zjs = emb[train_links[:, 1]]

        temperature = self.tau
        alpha = self.weight
        # 2
        n_view = self.n_view
        LARGE_NUM = 1e9
        hidden1, hidden2 = zis, zjs
        batch_size = hidden1.shape[0]
        hidden1_large = hidden1
        hidden2_large = hidden2

        if neg_l is None:
            num_classes = batch_size * n_view
        else:
            num_classes = batch_size * n_view + neg_l.shape[0]
            num_classes_2 = batch_size * n_view + neg_r.shape[0]

        labels = F.one_hot(torch.arange(start=0, end=batch_size, dtype=torch.int64), num_classes=num_classes).float()
        labels = labels.cuda()
        if neg_l is not None:
            labels_2 = F.one_hot(torch.arange(start=0, end=batch_size, dtype=torch.int64), num_classes=num_classes_2).float()
            labels_2 = labels_2.cuda()

        masks = F.one_hot(torch.arange(start=0, end=batch_size, dtype=torch.int64), num_classes=batch_size)
        masks = masks.cuda().float()
        logits_aa = torch.matmul(hidden1, torch.transpose(hidden1_large, 0, 1)) / temperature
        logits_aa = logits_aa - masks * LARGE_NUM

        logits_bb = torch.matmul(hidden2, torch.transpose(hidden2_large, 0, 1)) / temperature
        logits_bb = logits_bb - masks * LARGE_NUM

        if neg_l is not None:
            zins = emb[neg_l]
            zjns = emb[neg_r]
            logits_ana = torch.matmul(hidden1, torch.transpose(zins, 0, 1)) / temperature
            logits_bnb = torch.matmul(hidden2, torch.transpose(zjns, 0, 1)) / temperature

        logits_ab = torch.matmul(hidden1, torch.transpose(hidden2_large, 0, 1)) / temperature - masks*10
        logits_ba = torch.matmul(hidden2, torch.transpose(hidden1_large, 0, 1)) / temperature - masks*10

        # logits_a = torch.cat([logits_ab, self.intra_weight*logits_aa], dim=1)
        # logits_b = torch.cat([logits_ba, self.intra_weight*logits_bb], dim=1)
        if self.inversion:
            logits_a = torch.cat([logits_ab, logits_bb], dim=1)
            logits_b = torch.cat([logits_ba, logits_aa], dim=1)
        else:
            if neg_l is None:
                logits_a = torch.cat([logits_ab, logits_aa], dim=1)
                logits_b = torch.cat([logits_ba, logits_bb], dim=1)
            else:
                logits_a = torch.cat([logits_ab, logits_aa, logits_ana], dim=1)
                logits_b = torch.cat([logits_ba, logits_bb, logits_bnb], dim=1)

        if self.replay:
            loss_a, a_neg_idx = self.softXEnt(labels, logits_a, replay=True, neg_cross_kg=self.neg_cross_kg)
            if neg_l is not None:
                loss_b, b_neg_idx = self.softXEnt(labels_2, logits_b, replay=True, neg_cross_kg=self.neg_cross_kg)
                #
                a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0], neg_l]).cuda()
                b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1], neg_r]).cuda()
            else:
                loss_b, b_neg_idx = self.softXEnt(labels, logits_b, replay=True, neg_cross_kg=self.neg_cross_kg)
                a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0]]).cuda()
                b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1]]).cuda()

            a_neg = a_ea_cand[a_neg_idx]
            b_neg = b_ea_cand[b_neg_idx]
            return alpha * loss_a + (1 - alpha) * loss_b, a_neg, b_neg

        else:
            loss_a = self.softXEnt(labels, logits_a)
            loss_b = self.softXEnt(labels, logits_b)
            return alpha * loss_a + (1 - alpha) * loss_b








import torch
import torch.nn as nn
import torch.nn.functional as F


import torch
import torch.nn as nn
import torch.nn.functional as F


# class icl_loss(nn.Module):
#     def __init__(self,
#                  tau=0.05,
#                  ab_weight=0.5,
#                  n_view=2,
#                  intra_weight=1.0,
#                  inversion=False,
#                  replay=False,
#                  neg_cross_kg=False,
#                  soft_alpha=0.5,          # hard label 和 soft label 的插值系数
#                  pos_topk=3,              # 候选分布保留 top-k
#                  neg_topk=5,
#                  neg_weight=0.05,
#                  mutual_weight=1.0,       # 互选 mask 强度，0 表示不用
#                  conf_thresh=0.0,         # 低于该阈值可 fallback
#                  fallback_to_hard=True,
#                  mixup_alpha=0.4,         # Beta 分布参数
#                  align_weight=1.0,        # 分布对齐损失权重
#                  align_mode="js",         # "js" / "kl" / "mse"
#                  mixup_mode="random"):    # "random" / "none"
#         super(icl_loss, self).__init__()
#
#         self.tau = tau
#         self.weight = ab_weight
#         self.n_view = n_view
#         self.intra_weight = intra_weight
#         self.inversion = inversion
#         self.replay = replay
#         self.neg_cross_kg = neg_cross_kg
#
#         self.soft_alpha = soft_alpha
#         self.pos_topk = pos_topk
#         self.neg_topk = neg_topk
#         self.neg_weight = neg_weight
#
#         self.mutual_weight = mutual_weight
#         self.conf_thresh = conf_thresh
#         self.fallback_to_hard = fallback_to_hard
#
#         self.mixup_alpha = mixup_alpha
#         self.align_weight = align_weight
#         self.align_mode = align_mode
#         self.mixup_mode = mixup_mode
#
#     # =========================================================
#     # 基础损失
#     # =========================================================
#     def softXEnt(self, target, logits, replay=False, neg_cross_kg=False):
#         logprobs = F.log_softmax(logits, dim=1)
#         loss = -(target * logprobs).sum() / logits.shape[0]
#
#         if replay:
#             device = logits.device
#             idx = torch.arange(start=0, end=logprobs.shape[0], dtype=torch.int64, device=device)
#             stg_neg = logits.argmax(dim=1)
#
#             logits_clone = logits.clone()
#             logits_clone[idx, stg_neg] = -1e9
#
#             stg_neg_2 = logits_clone.argmax(dim=1)
#             tmp = idx.eq(stg_neg)
#             neg_idx = stg_neg - stg_neg * tmp + stg_neg_2 * tmp
#             return loss, neg_idx
#
#         return loss
#
#     def weighted_softXEnt(self, target, logits, sample_weight=None):
#         logprobs = F.log_softmax(logits, dim=1)
#         loss_per_sample = -(target * logprobs).sum(dim=1)
#
#         if sample_weight is not None:
#             sample_weight = sample_weight.detach()
#             sample_weight = sample_weight / sample_weight.sum().clamp_min(1e-12)
#             loss = (loss_per_sample * sample_weight).sum()
#         else:
#             loss = loss_per_sample.mean()
#
#         return loss
#
#     def distribution_align_loss(self, target, logits, sample_weight=None, mode="js"):
#         """
#         target: [B, C] 概率分布
#         logits: [B, C]
#         """
#         prob = F.softmax(logits, dim=1)
#         target = target.detach()
#
#         if mode == "kl":
#             # KL(target || prob)
#             loss_per_sample = (target * (torch.log(target.clamp_min(1e-12)) - torch.log(prob.clamp_min(1e-12)))).sum(dim=1)
#
#         elif mode == "mse":
#             loss_per_sample = ((prob - target) ** 2).sum(dim=1)
#
#         elif mode == "js":
#             m = 0.5 * (target + prob)
#             kl_tm = (target * (torch.log(target.clamp_min(1e-12)) - torch.log(m.clamp_min(1e-12)))).sum(dim=1)
#             kl_pm = (prob * (torch.log(prob.clamp_min(1e-12)) - torch.log(m.clamp_min(1e-12)))).sum(dim=1)
#             loss_per_sample = 0.5 * (kl_tm + kl_pm)
#
#         else:
#             raise ValueError(f"Unsupported align mode: {mode}")
#
#         if sample_weight is not None:
#             sample_weight = sample_weight.detach()
#             sample_weight = sample_weight / sample_weight.sum().clamp_min(1e-12)
#             return (loss_per_sample * sample_weight).sum()
#         else:
#             return loss_per_sample.mean()
#
#     # =========================================================
#     # 候选分布构造
#     # =========================================================
#     def build_candidate_distribution(self, logits, topk=3, mutual_mask=None):
#         """
#         logits: [B, B]
#         返回 top-k soft candidate distribution
#         """
#         prob = F.softmax(logits.detach(), dim=1)
#
#         if mutual_mask is not None:
#             # mutual_weight=1 时完全按 mutual 过滤
#             # mutual_weight in (0,1) 时作为软融合
#             prob = prob * ((1.0 - self.mutual_weight) + self.mutual_weight * mutual_mask)
#
#         if topk is not None and topk > 0 and topk < prob.size(1):
#             topv, topi = torch.topk(prob, k=topk, dim=1)
#             mask = torch.zeros_like(prob)
#             mask.scatter_(1, topi, 1.0)
#             prob = prob * mask
#
#         prob = prob / prob.sum(dim=1, keepdim=True).clamp_min(1e-12)
#         return prob
#
#     def build_mutual_mask(self, logits_ab, logits_ba, topk=3):
#         """
#         mutual mask:
#         a_i 选 j 且 b_j 也选 i，则 mutual_mask[i, j] = 1
#         """
#         with torch.no_grad():
#             prob_ab = F.softmax(logits_ab.detach(), dim=1)   # [B, B]
#             prob_ba = F.softmax(logits_ba.detach(), dim=1)   # [B, B]
#
#             _, idx_ab = torch.topk(prob_ab, k=min(topk, prob_ab.size(1)), dim=1)  # [B, k]
#             _, idx_ba = torch.topk(prob_ba, k=min(topk, prob_ba.size(1)), dim=1)  # [B, k]
#
#             B = prob_ab.size(0)
#             device = prob_ab.device
#
#             mask_ab = torch.zeros(B, B, device=device)
#             mask_ba = torch.zeros(B, B, device=device)
#
#             mask_ab.scatter_(1, idx_ab, 1.0)
#             mask_ba.scatter_(1, idx_ba, 1.0)
#
#             # mutual: mask_ab[i,j] == 1 and mask_ba[j,i] == 1
#             mutual = mask_ab * mask_ba.t()
#             return mutual
#
#     def compute_confidence(self, logits):
#         """
#         用 top1-top2 margin 作为置信度
#         logits: [B, B]
#         """
#         with torch.no_grad():
#             prob = F.softmax(logits.detach(), dim=1)
#             top2 = torch.topk(prob, k=min(2, prob.size(1)), dim=1).values
#             if top2.size(1) == 2:
#                 conf = top2[:, 0] - top2[:, 1]
#             else:
#                 conf = top2[:, 0]
#             return conf
#
#     # =========================================================
#     # mixup
#     # =========================================================
#     def sample_lambda(self, batch_size, device):
#         if self.mixup_alpha <= 0:
#             return torch.ones(batch_size, device=device)
#
#         beta = torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha)
#         lam = beta.sample((batch_size,)).to(device)
#         lam = torch.max(lam, 1.0 - lam)   # 倾向保留当前样本主成分
#         return lam
#
#     def mixup_distribution(self, target):
#         """
#         target: [B, C]
#         return mixed_target, perm, lam
#         """
#         if self.mixup_mode == "none":
#             B = target.size(0)
#             lam = torch.ones(B, device=target.device)
#             perm = torch.arange(B, device=target.device)
#             return target, perm, lam
#
#         B = target.size(0)
#         device = target.device
#         perm = torch.randperm(B, device=device)
#         lam = self.sample_lambda(B, device).unsqueeze(1)  # [B,1]
#
#         mixed = lam * target + (1.0 - lam) * target[perm]
#         mixed = mixed / mixed.sum(dim=1, keepdim=True).clamp_min(1e-12)
#         return mixed, perm, lam.squeeze(1)
#
#     # =========================================================
#     # forward
#     # =========================================================
#     def forward(self, emb, train_links, flag, neg_l=None, neg_r=None, norm=True):
#         if norm:
#             emb = F.normalize(emb, dim=1)
#
#         device = emb.device
#
#         zis = emb[train_links[:, 0]]
#         zjs = emb[train_links[:, 1]]
#
#         temperature = self.tau
#         alpha = self.weight
#         batch_size = zis.shape[0]
#
#         hidden1, hidden2 = zis, zjs
#         hidden1_large = hidden1
#         hidden2_large = hidden2
#
#         if neg_l is None:
#             num_classes = batch_size * self.n_view
#             num_classes_2 = num_classes
#         else:
#             num_classes = batch_size * self.n_view + neg_l.shape[0]
#             num_classes_2 = batch_size * self.n_view + neg_r.shape[0]
#
#         # =====================================================
#         # logits
#         # =====================================================
#         LARGE_NUM = 1e9
#         masks = F.one_hot(
#             torch.arange(start=0, end=batch_size, dtype=torch.int64, device=device),
#             num_classes=batch_size
#         ).float()
#
#         logits_aa = torch.matmul(hidden1, torch.transpose(hidden1_large, 0, 1)) / temperature
#         logits_aa = logits_aa - masks * LARGE_NUM
#
#         logits_bb = torch.matmul(hidden2, torch.transpose(hidden2_large, 0, 1)) / temperature
#         logits_bb = logits_bb - masks * LARGE_NUM
#
#         logits_ana, logits_bnb = None, None
#         if neg_l is not None:
#             zins = emb[neg_l]
#             zjns = emb[neg_r]
#             logits_ana = torch.matmul(hidden1, torch.transpose(zins, 0, 1)) / temperature
#             logits_bnb = torch.matmul(hidden2, torch.transpose(zjns, 0, 1)) / temperature
#
#         logits_ab = torch.matmul(hidden1, torch.transpose(hidden2_large, 0, 1)) / temperature
#         logits_ba = torch.matmul(hidden2, torch.transpose(hidden1_large, 0, 1)) / temperature
#
#         if self.inversion:
#             logits_a_hard = torch.cat([logits_ab, logits_bb], dim=1)
#             logits_b_hard = torch.cat([logits_ba, logits_aa], dim=1)
#         else:
#             if neg_l is None:
#                 logits_a_hard = torch.cat([logits_ab, logits_aa], dim=1)
#                 logits_b_hard = torch.cat([logits_ba, logits_bb], dim=1)
#             else:
#                 logits_a_hard = torch.cat([logits_ab, logits_aa, logits_ana], dim=1)
#                 logits_b_hard = torch.cat([logits_ba, logits_bb, logits_bnb], dim=1)
#
#         # =====================================================
#         # flag == 0 : 原始硬标签
#         # =====================================================
#         if flag == 0:
#             labels_a = F.one_hot(
#                 torch.arange(batch_size, dtype=torch.int64, device=device),
#                 num_classes=num_classes
#             ).float()
#
#             if neg_l is not None:
#                 labels_b = F.one_hot(
#                     torch.arange(batch_size, dtype=torch.int64, device=device),
#                     num_classes=num_classes_2
#                 ).float()
#             else:
#                 labels_b = labels_a
#
#             logits_a = logits_a_hard
#             logits_b = logits_b_hard
#
#         # =====================================================
#         # flag == 1 : mixup + 候选分布对齐
#         # =====================================================
#         elif flag == 1:
#             # ---------- 1) 硬标签 ----------
#             hard_labels_a = F.one_hot(
#                 torch.arange(batch_size, dtype=torch.int64, device=device),
#                 num_classes=logits_a_hard.size(1)
#             ).float()
#
#             hard_labels_b = F.one_hot(
#                 torch.arange(batch_size, dtype=torch.int64, device=device),
#                 num_classes=logits_b_hard.size(1)
#             ).float()
#
#             # ---------- 2) mutual mask ----------
#             mutual_mask = None
#             if self.mutual_weight > 0:
#                 mutual_mask = self.build_mutual_mask(logits_ab, logits_ba, topk=self.pos_topk)
#
#             # ---------- 3) 候选分布 ----------
#             # 这里只在 cross-view 的前 B 个候选上构造 soft candidate distribution
#             cand_pos_a = self.build_candidate_distribution(
#                 logits_ab, topk=self.pos_topk, mutual_mask=mutual_mask
#             )  # [B, B]
#
#             cand_pos_b = self.build_candidate_distribution(
#                 logits_ba, topk=self.pos_topk, mutual_mask=mutual_mask.t() if mutual_mask is not None else None
#             )  # [B, B]
#
#             # ---------- 4) 对候选分布做 mixup ----------
#             cand_pos_a_mix, perm_a, lam_a = self.mixup_distribution(cand_pos_a)
#             cand_pos_b_mix, perm_b, lam_b = self.mixup_distribution(cand_pos_b)
#
#             # ---------- 5) 扩展到 full label 维度 ----------
#             labels_a_soft = torch.zeros(batch_size, logits_a_hard.size(1), device=device)
#             labels_b_soft = torch.zeros(batch_size, logits_b_hard.size(1), device=device)
#
#             labels_a_soft[:, :batch_size] = cand_pos_a_mix
#             labels_b_soft[:, :batch_size] = cand_pos_b_mix
#
#             # ---------- 6) hard + mixed candidate 插值 ----------
#             labels_a = self.soft_alpha * labels_a_soft
#             labels_b = self.soft_alpha * labels_b_soft
#
#             labels_a = labels_a / labels_a.sum(dim=1, keepdim=True).clamp_min(1e-12)
#             labels_b = labels_b / labels_b.sum(dim=1, keepdim=True).clamp_min(1e-12)
#
#             # ---------- 7) 置信度 ----------
#             conf_a = self.compute_confidence(logits_ab)
#             conf_b = self.compute_confidence(logits_ba)
#
#             # 低置信：权重小；也可 fallback 到硬标签
#             conf_a = conf_a.clamp_min(0.0)
#             conf_b = conf_b.clamp_min(0.0)
#
#             if self.fallback_to_hard:
#                 mask_a = conf_a <= self.conf_thresh
#                 mask_b = conf_b <= self.conf_thresh
#                 if mask_a.any():
#                     labels_a[mask_a] = hard_labels_a[mask_a]
#                 if mask_b.any():
#                     labels_b[mask_b] = hard_labels_b[mask_b]
#
#             logits_a = logits_a_hard
#             logits_b = logits_b_hard
#
#         else:
#             raise ValueError(f"Unsupported flag: {flag}")
#
#         # =====================================================
#         # replay 分支
#         # =====================================================
#         if self.replay:
#             if flag == 0:
#                 loss_a, a_neg_idx = self.softXEnt(labels_a, logits_a, replay=True, neg_cross_kg=self.neg_cross_kg)
#                 loss_b, b_neg_idx = self.softXEnt(labels_b, logits_b, replay=True, neg_cross_kg=self.neg_cross_kg)
#
#                 if neg_l is not None:
#                     a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0], neg_l]).to(device)
#                     b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1], neg_r]).to(device)
#                 else:
#                     a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0]]).to(device)
#                     b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1]]).to(device)
#
#                 a_neg = a_ea_cand[a_neg_idx]
#                 b_neg = b_ea_cand[b_neg_idx]
#                 return alpha * loss_a + (1 - alpha) * loss_b, a_neg, b_neg
#
#             elif flag == 1:
#                 # flag=1 下 replay 不再返回伪标签负样本，只返回 loss
#                 loss_a_ce = self.weighted_softXEnt(labels_a, logits_a, sample_weight=conf_a)
#                 loss_b_ce = self.weighted_softXEnt(labels_b, logits_b, sample_weight=conf_b)
#
#                 loss_a_align = self.distribution_align_loss(
#                     labels_a, logits_a, sample_weight=conf_a, mode=self.align_mode
#                 )
#                 loss_b_align = self.distribution_align_loss(
#                     labels_b, logits_b, sample_weight=conf_b, mode=self.align_mode
#                 )
#
#                 loss_a = loss_a_ce + self.align_weight * loss_a_align
#                 loss_b = loss_b_ce + self.align_weight * loss_b_align
#
#                 return alpha * loss_a + (1 - alpha) * loss_b, None, None
#
#         # =====================================================
#         # 非 replay 分支
#         # =====================================================
#         else:
#             if flag == 0:
#                 loss_a = self.softXEnt(labels_a, logits_a)
#                 loss_b = self.softXEnt(labels_b, logits_b)
#
#             elif flag == 1:
#                 loss_a_ce = self.weighted_softXEnt(labels_a, logits_a, sample_weight=conf_a)
#                 loss_b_ce = self.weighted_softXEnt(labels_b, logits_b, sample_weight=conf_b)
#
#                 loss_a_align = self.distribution_align_loss(
#                     labels_a, logits_a, sample_weight=conf_a, mode=self.align_mode
#                 )
#                 loss_b_align = self.distribution_align_loss(
#                     labels_b, logits_b, sample_weight=conf_b, mode=self.align_mode
#                 )
#
#                 loss_a = [loss_a_ce + self.align_weight * loss_a_align]*0.1
#                 loss_b = [loss_b_ce + self.align_weight * loss_b_align]*0.1
#
#             return alpha * loss_a + (1 - alpha) * loss_b

class icl_loss(nn.Module):

    def __init__(self, tau=0.05, ab_weight=0.5, n_view=2, intra_weight=1.0, inversion=False, replay=False,
                 neg_cross_kg=False, robust_ce_q=0.7, robust_ce_mix=0.5):
        super(icl_loss, self).__init__()
        self.tau = tau
        self.sim = cosine_sim
        self.weight = ab_weight  # the factor of a->b and b<-a
        self.n_view = n_view
        self.intra_weight = intra_weight  # the factor of aa and bb
        self.inversion = inversion
        self.replay = replay
        self.neg_cross_kg = neg_cross_kg
        self.robust_ce_q = robust_ce_q
        self.robust_ce_mix = robust_ce_mix




    def softXEnt(self, target, logits, flag=0):
        # 1. 标准交叉熵部分 (原有逻辑)
        logprobs = F.log_softmax(logits, dim=1)
        ce_vec = -(target * logprobs).sum(dim=1)
        if flag < 2:
            return ce_vec.mean()

        pos_prob = (target * logprobs.exp()).sum(dim=1).clamp_min(1e-8)
        if abs(self.robust_ce_q) < 1e-8:
            gce_vec = -torch.log(pos_prob)
        else:
            gce_vec = (1.0 - pos_prob.pow(self.robust_ce_q)) / self.robust_ce_q



        # 最终 Loss = 原始 CE + 权重 * 鲁棒项
        return (1.0 - self.robust_ce_mix) * ce_vec + self.robust_ce_mix * gce_vec

    # train_links[:, 0]: shape: (2239,)
    # array([11303,  2910,  2072, ..., 10504, 13555,  8416], dtype=int32)

    def forward(self, emb, train_links,flag, neg_l=None, neg_r=None, norm=True):
        if norm:
            emb = F.normalize(emb, dim=1)
        num_ent = emb.shape[0]
        # Get (normalized) hidden1 and hidden2.
        zis = emb[train_links[:, 0]]
        zjs = emb[train_links[:, 1]]

        temperature = self.tau
        alpha = self.weight
        # 2
        n_view = self.n_view
        LARGE_NUM = 1e9
        hidden1, hidden2 = zis, zjs
        batch_size = hidden1.shape[0]
        hidden1_large = hidden1
        hidden2_large = hidden2

        if neg_l is None:
            num_classes = batch_size * n_view
        else:
            num_classes = batch_size * n_view + neg_l.shape[0]
            num_classes_2 = batch_size * n_view + neg_r.shape[0]

        labels = F.one_hot(torch.arange(start=0, end=batch_size, dtype=torch.int64), num_classes=num_classes).float()
        # labels = self.smooth_one_hot(batch_size, num_classes, eps=0.1)
        labels = labels.cuda()
        if neg_l is not None:
            labels_2 = F.one_hot(torch.arange(start=0, end=batch_size, dtype=torch.int64), num_classes=num_classes_2).float()
            labels_2 = labels_2.cuda()

        masks = F.one_hot(torch.arange(start=0, end=batch_size, dtype=torch.int64), num_classes=batch_size)
        masks = masks.cuda().float()
        logits_aa = torch.matmul(hidden1, torch.transpose(hidden1_large, 0, 1)) / temperature
        logits_aa = logits_aa - masks * LARGE_NUM

        logits_bb = torch.matmul(hidden2, torch.transpose(hidden2_large, 0, 1)) / temperature
        logits_bb = logits_bb - masks * LARGE_NUM

        if neg_l is not None:
            zins = emb[neg_l]
            zjns = emb[neg_r]
            logits_ana = torch.matmul(hidden1, torch.transpose(zins, 0, 1)) / temperature
            logits_bnb = torch.matmul(hidden2, torch.transpose(zjns, 0, 1)) / temperature



        logits_ab = torch.matmul(hidden1, torch.transpose(hidden2_large, 0, 1)) / temperature
        logits_ba = torch.matmul(hidden2, torch.transpose(hidden1_large, 0, 1)) / temperature


        if self.inversion:
            logits_a = torch.cat([logits_ab, logits_bb], dim=1)
            logits_b = torch.cat([logits_ba, logits_aa], dim=1)
        else:
            if neg_l is None:
                logits_a = torch.cat([logits_ab, logits_aa], dim=1)
                logits_b = torch.cat([logits_ba, logits_bb], dim=1)
            else:
                logits_a = torch.cat([logits_ab, logits_aa, logits_ana], dim=1)
                logits_b = torch.cat([logits_ba, logits_bb, logits_bnb], dim=1)

        if self.replay:
            loss_a, a_neg_idx = self.softXEnt(labels, logits_a, replay=True, neg_cross_kg=self.neg_cross_kg)
            if neg_l is not None:
                loss_b, b_neg_idx = self.softXEnt(labels_2, logits_b, replay=True, neg_cross_kg=self.neg_cross_kg)
                #
                a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0], neg_l]).cuda()
                b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1], neg_r]).cuda()
            else:
                loss_b, b_neg_idx = self.softXEnt(labels, logits_b, replay=True, neg_cross_kg=self.neg_cross_kg)
                a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0]]).cuda()
                b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1]]).cuda()

            a_neg = a_ea_cand[a_neg_idx]
            b_neg = b_ea_cand[b_neg_idx]
            return alpha * loss_a + (1 - alpha) * loss_b, a_neg, b_neg

        else:
            loss_a = self.softXEnt(labels, logits_a,flag)
            loss_b = self.softXEnt(labels, logits_b,flag)
            return alpha * loss_a + (1 - alpha) * loss_b


class icls_loss(nn.Module):

    def __init__(self, tau=0.05, ab_weight=0.5, n_view=2, intra_weight=1.0, inversion=False, replay=False,
                 neg_cross_kg=False, robust_ce_q=0.7, robust_ce_mix=0.5):
        super(icls_loss, self).__init__()
        self.tau = tau
        self.sim = cosine_sim
        self.weight = ab_weight  # the factor of a->b and b<-a
        self.n_view = n_view
        self.intra_weight = intra_weight  # the factor of aa and bb
        self.inversion = inversion
        self.replay = replay
        self.neg_cross_kg = neg_cross_kg
        self.robust_ce_q = robust_ce_q
        self.robust_ce_mix = robust_ce_mix



    def softXEnt(self, target, logits, flag=0):
        # 1. 标准交叉熵部分 (原有逻辑)
        logprobs = F.log_softmax(logits, dim=1)
        ce_vec = -(target * logprobs).sum(dim=1)
        if flag < 2:
            return ce_vec.mean()

        pos_prob = (target * logprobs.exp()).sum(dim=1).clamp_min(1e-8)
        if abs(self.robust_ce_q) < 1e-8:
            gce_vec = -torch.log(pos_prob)
        else:
            gce_vec = (1.0 - pos_prob.pow(self.robust_ce_q)) / self.robust_ce_q





        # 最终 Loss = 原始 CE + 权重 * 鲁棒项
        return (1.0 - self.robust_ce_mix) * ce_vec + self.robust_ce_mix * gce_vec

    # train_links[:, 0]: shape: (2239,)
    # array([11303,  2910,  2072, ..., 10504, 13555,  8416], dtype=int32)

    def forward(self, emb, train_links,flag, neg_l=None, neg_r=None, norm=True):
        if norm:
            emb = F.normalize(emb, dim=1)
        num_ent = emb.shape[0]
        # Get (normalized) hidden1 and hidden2.
        zis = emb[train_links[:, 0]]
        zjs = emb[train_links[:, 1]]

        temperature = self.tau
        alpha = self.weight
        # 2
        n_view = self.n_view
        LARGE_NUM = 1e9
        hidden1, hidden2 = zis, zjs
        batch_size = hidden1.shape[0]
        hidden1_large = hidden1
        hidden2_large = hidden2

        if neg_l is None:
            num_classes = batch_size * n_view
        else:
            num_classes = batch_size * n_view + neg_l.shape[0]
            num_classes_2 = batch_size * n_view + neg_r.shape[0]

        labels = F.one_hot(torch.arange(start=0, end=batch_size, dtype=torch.int64), num_classes=num_classes).float()
        # labels = self.smooth_one_hot(batch_size, num_classes, eps=0.1)
        labels = labels.cuda()
        if neg_l is not None:
            labels_2 = F.one_hot(torch.arange(start=0, end=batch_size, dtype=torch.int64), num_classes=num_classes_2).float()
            labels_2 = labels_2.cuda()

        masks = F.one_hot(torch.arange(start=0, end=batch_size, dtype=torch.int64), num_classes=batch_size)
        masks = masks.cuda().float()
        logits_aa = torch.matmul(hidden1, torch.transpose(hidden1_large, 0, 1)) / temperature
        logits_aa = logits_aa - masks * LARGE_NUM

        logits_bb = torch.matmul(hidden2, torch.transpose(hidden2_large, 0, 1)) / temperature
        logits_bb = logits_bb - masks * LARGE_NUM

        if neg_l is not None:
            zins = emb[neg_l]
            zjns = emb[neg_r]
            logits_ana = torch.matmul(hidden1, torch.transpose(zins, 0, 1)) / temperature
            logits_bnb = torch.matmul(hidden2, torch.transpose(zjns, 0, 1)) / temperature



        logits_ab = torch.matmul(hidden1, torch.transpose(hidden2_large, 0, 1)) / temperature
        logits_ba = torch.matmul(hidden2, torch.transpose(hidden1_large, 0, 1)) / temperature


        if self.inversion:
            logits_a = torch.cat([logits_ab, logits_bb], dim=1)
            logits_b = torch.cat([logits_ba, logits_aa], dim=1)
        else:
            if neg_l is None:
                logits_a = torch.cat([logits_ab, logits_aa], dim=1)
                logits_b = torch.cat([logits_ba, logits_bb], dim=1)
            else:
                logits_a = torch.cat([logits_ab, logits_aa, logits_ana], dim=1)
                logits_b = torch.cat([logits_ba, logits_bb, logits_bnb], dim=1)

        if self.replay:
            loss_a, a_neg_idx = self.softXEnt(labels, logits_a, replay=True, neg_cross_kg=self.neg_cross_kg)
            if neg_l is not None:
                loss_b, b_neg_idx = self.softXEnt(labels_2, logits_b, replay=True, neg_cross_kg=self.neg_cross_kg)
                #
                a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0], neg_l]).cuda()
                b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1], neg_r]).cuda()
            else:
                loss_b, b_neg_idx = self.softXEnt(labels, logits_b, replay=True, neg_cross_kg=self.neg_cross_kg)
                a_ea_cand = torch.cat([train_links[:, 1], train_links[:, 0]]).cuda()
                b_ea_cand = torch.cat([train_links[:, 0], train_links[:, 1]]).cuda()

            a_neg = a_ea_cand[a_neg_idx]
            b_neg = b_ea_cand[b_neg_idx]
            return alpha * loss_a + (1 - alpha) * loss_b, a_neg, b_neg

        else:
            loss_a = self.softXEnt(labels, logits_a,flag)
            loss_b = self.softXEnt(labels, logits_b,flag)
            return alpha * loss_a + (1 - alpha) * loss_b
