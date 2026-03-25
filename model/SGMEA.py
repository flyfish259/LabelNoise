import types
import torch
import transformers
import torch.nn.functional as F
import torch.nn as nn
from torch.nn import CrossEntropyLoss
import numpy as np
import pdb
import math
from .Tool_model import AutomaticWeightedLoss
from .SGMEA_tools import MultiModalEncoder
from .SGMEA_loss import CustomMultiLossLayer, icl_loss,icls_loss

from src.utils import pairwise_distances
import os.path as osp
import json


def ectr_loss_for_alignment(emb, pairs, pred, tau=0.3, eps=1e-6):
    """
    emb_g1: [N1, D]  (already after ffc)
    emb_g2: [N2, D]
    pairs:  [B, 2]   pairs[:,0]=idx in G1, pairs[:,1]=idx in G2
    pred:   prediction MLP h(·) like SimSiam
    """
    idx1 = pairs[:, 0]
    idx2 = pairs[:, 1]

    z1 = emb[idx1]              # [B, D]
    z2 = emb[idx2]              # [B, D]

    # predictor branch
    q1 = pred(z1)                  # [B, D]
    q2 = pred(z2)                  # [B, D]

    # normalize (tilde)
    z1n = F.normalize(z1.detach(), dim=-1)  # stopgrad on z
    z2n = F.normalize(z2.detach(), dim=-1)
    q1n = F.normalize(q1, dim=-1)
    q2n = F.normalize(q2, dim=-1)

    # similarity in [-1, 1]
    s12 = (q1n * z2n).sum(dim=-1)   # [B]
    s21 = (q2n * z1n).sum(dim=-1)   # [B]

    # confidence gate: simplest choice = cosine(z1, z2)
    conf = (F.normalize(z1, dim=-1) * F.normalize(z2, dim=-1)).sum(dim=-1)  # [B]
    mask = (conf >= tau).float()  # [B]

    # Lectr = log(1 - sim) + log(1 - sim_reverse)
    # clamp to avoid log(0) when sim -> 1
    term12 = torch.log(torch.clamp(1.0 - s12, min=eps))
    term21 = torch.log(torch.clamp(1.0 - s21, min=eps))
    loss_vec = (term12 + term21) * mask

    # if nothing passes the mask, fallback to zero (or remove mask temporarily)
    denom = mask.sum().clamp_min(1.0)
    return loss_vec.sum() / denom


class VIBGate(nn.Module):
    def __init__(self, emb_dim: int, bottleneck_dim: int = 64, hidden: int = 256):
        super().__init__()
        # x = [za, zb, |za-zb|, za*zb, cos] -> dim = 4d + 1
        in_dim = emb_dim

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, bottleneck_dim)
        self.logvar = nn.Linear(hidden, bottleneck_dim)



    def forward(self, za,sample=True):
        # normalize helps cosine behave nicely
        za_n = F.normalize(za, dim=-1)
        h = self.encoder(za_n)
        mu = self.mu(h)
        logvar = self.logvar(h).clamp(-10, 10)  # avoid numerical issues
        if sample:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            t = mu + std * eps
        else:
            t = mu


        return std


@torch.no_grad()
def make_pseudo_labels(loss_vec, keep_ratio=0.7, drop_ratio=0.1):
    """
    loss_vec: [B]  每个pair的对齐损失
    return:
      mask: 哪些样本用于训练gate
      y:    伪标签 (1=clean, 0=noisy)
    """
    B = loss_vec.numel()
    idx = torch.argsort(loss_vec)  # small -> large
    n_keep = int(B * keep_ratio)
    n_drop = int(B * drop_ratio)

    keep_idx = idx[:n_keep]
    drop_idx = idx[-n_drop:] if n_drop > 0 else idx[:0]

    mask = torch.zeros(B, dtype=torch.bool, device=loss_vec.device)
    y = torch.full((B,), -1.0, device=loss_vec.device)

    mask[keep_idx] = True
    y[keep_idx] = 1.0

    if n_drop > 0:
        mask[drop_idx] = True
        y[drop_idx] = 0.0

    return mask, y


def train_step(joint_emb, batch, gate: VIBGate,  tau=0.05,
               beta_kl=1e-3, lambda_noisy=0.1,
               keep_ratio=0.7, drop_ratio=0.1):
    """
    joint_emb: [N, d]  (可训练 or 输出向量)
    batch: [B,2]  batch[:,0] from KG-A, batch[:,1] from KG-B
    """
    a = batch[:, 0]
    b = batch[:, 1]
    za = joint_emb[a]  # [B,d]
    zb = joint_emb[b]  # [B,d]

    # ----- 1) compute alignment logits for InfoNCE (example) -----
    za_n = F.normalize(za, dim=-1)
    zb_n = F.normalize(zb, dim=-1)
    logits = (za_n @ zb_n.t()) / tau      # [B,B]
    labels = torch.arange(logits.size(0), device=logits.device)

    loss_a2b = F.cross_entropy(logits, labels, reduction='none')          # [B]
    loss_b2a = F.cross_entropy(logits.t(), labels, reduction='none')      # [B]
    loss_vec = 0.5 * (loss_a2b + loss_b2a)                                # [B]

    # ----- 2) pseudo-labels for gate -----
    mask, y = make_pseudo_labels(loss_vec, keep_ratio, drop_ratio)

    # ----- 3) VIB gate forward -----
    w, kl = gate(za.detach(), zb.detach(), sample=True)  # detach避免gate反过来“作弊”拉embedding

    # gate supervision (only masked samples)
    if mask.any():
        gate_bce = F.binary_cross_entropy(w[mask], y[mask])
    else:
        gate_bce = torch.tensor(0.0, device=loss_vec.device)

    gate_loss = gate_bce + beta_kl * kl.mean()

    # ----- 4) main loss with soft weights -----
    # 防止塌缩：让 w 的均值接近一个目标 (例如 r=keep_ratio)
    r = keep_ratio
    reg_mean = (w.mean() - r).pow(2)

    # clean: 强监督对齐（加权）
    loss_clean = (w * loss_vec).mean()

    # noisy: 一个很轻的正则（示例：鼓励 noisy 样本不要过度相似，避免错配被强拉近）
    # 你也可以换成同实体两视图一致性（如果你有两次dropout得到两个joint_emb视图）
    loss_noisy = ((1 - w) * (za_n * zb_n).sum(dim=-1).clamp_min(0.0)).mean()

    main_loss = loss_clean + lambda_noisy * loss_noisy + 0.1 * reg_mean

    total = main_loss + 0.5 * gate_loss
    stats = {
        "loss_total": total.item(),
        "loss_main": main_loss.item(),
        "loss_gate": gate_loss.item(),
        "w_mean": w.mean().item(),
        "clean_loss_mean": loss_vec.mean().item()
    }
    return total, stats


class VIBEncoder(nn.Module):
    # 注意：这里的 input_dim 默认值改为了 300
    def __init__(self, input_dim=300, hidden_dim=256, latent_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h = self.mlp(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class MultiModalVIBFusion(nn.Module):
    # 增加了 num_modalities 参数，让代码具有通用性
    def __init__(self, num_modalities=6, input_dim=300, latent_dim=128, gamma=1.0):
        super().__init__()
        self.num_modalities = num_modalities
        self.gamma = gamma
        self.latent_dim = latent_dim

        # 【核心改动 1】：使用 nn.ModuleList 动态创建 6 个编码器
        self.encoders = nn.ModuleList([
            VIBEncoder(input_dim=input_dim//num_modalities, latent_dim=latent_dim//num_modalities)
            for _ in range(num_modalities)
        ])

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def compute_kl_divergence(self, mu, logvar):
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

    # 【核心改动 2】：输入改为一个列表 xs，包含 6 个模态的张量
    def forward(self, xs):
        assert len(xs) == self.num_modalities, f"Expected {self.num_modalities} inputs, got {len(xs)}"

        mus, logvars, zs, ws = [], [], [], []
        kl_loss = 0.0

        # 使用循环遍历 6 个模态，大大简化代码
        for i in range(self.num_modalities):
            # 1. 编码获取参数
            mu, logvar = self.encoders[i](xs[i])
            # 4. 计算权重 (基于方差的负指数)
            var = torch.exp(logvar)
            #w = torch.exp(-self.gamma * var.mean(dim=1, keepdim=True))
            w = torch.exp(-self.gamma * var.mean(dim=1, keepdim=True))
            ws.append(w)



        # 6. 计算实体的整体置信度权重 (用于后续过滤噪声标签)
        # 取 6 个未归一化权重的平均值
        entity_weights = (sum(ws) / self.num_modalities).squeeze()

        return  entity_weights,mu

class EntityWeightAttn(nn.Module):
    """
    输入: embs = [h1,...,hM], 每个 hi: [N, per_dim]
    输出: entity_weights: [N] in (0,1), 以及 modal_alpha: [N,M]
    """
    def __init__(self, num_modalities=6, input_dim=300, hidden=256):
        super().__init__()
        self.num_modalities = num_modalities
        self.input_dim = input_dim
        self.per_dim = input_dim // num_modalities  # 对齐你的 VIBEncoder input_dim//num_modalities

        # 模态打分网络：对每个实体的每个模态向量打分
        self.score = nn.Sequential(
            nn.Linear(self.per_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1)
        )

        # 从融合后的实体表示 -> 实体权重
        self.to_w = nn.Sequential(
            nn.Linear(self.per_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, embs):
        # embs: list length = M, each [N, per_dim]
        assert isinstance(embs, (list, tuple)) and len(embs) == self.num_modalities

        H = torch.stack(embs, dim=1)          # [N, M, per_dim]
        s = self.score(H).squeeze(-1)         # [N, M]
        alpha = F.softmax(s, dim=1)           # [N, M]
        z = (alpha.unsqueeze(-1) * H).sum(1)  # [N, per_dim]

        w = torch.sigmoid(self.to_w(z)).squeeze(-1)  # [N]
        return w, alpha

class EntityWeightMLP(nn.Module):
    def __init__(self, num_modalities=6, input_dim=50, hidden=128):
        super().__init__()
        in_dim = input_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, embs):
        # embs: list of [N, per_dim]
        x = torch.cat(embs, dim=-1)              # [N, M*per_dim]
        w = torch.sigmoid(self.mlp(x)).squeeze(-1)  # [N]
        return w,x

class SGMEA(nn.Module):
    def __init__(self, kgs, args):
        super().__init__()
        self.kgs = kgs
        self.args = args
        self.img_features = F.normalize(torch.FloatTensor(kgs["images_list"])).cuda()
        self.input_idx = kgs["input_idx"].cuda()
        self.adj = kgs["adj"].cuda()
        self.rel_features = torch.Tensor(kgs["rel_features"]).cuda()
        self.att_features = torch.Tensor(kgs["att_features"]).cuda()
        self.name_features = None
        self.char_features = None
        if kgs["name_features"] is not None:
            self.name_features = kgs["name_features"].cuda()
        if kgs["char_features"] is not None:
            self.char_features = torch.tensor(kgs['char_features']).cuda()

        img_dim = self._get_img_dim(kgs)

        char_dim = kgs["char_features"].shape[1] if self.char_features is not None else 100

        self.multimodal_encoder = MultiModalEncoder(args=self.args,
                                                    ent_num=kgs["ent_num"],
                                                    img_feature_dim=img_dim,
                                                    char_feature_dim=char_dim,
                                                    use_project_head=self.args.use_project_head,
                                                    attr_input_dim=kgs["att_features"].shape[1])

        self.multi_loss_layer = CustomMultiLossLayer(loss_num=11)
        self.criterion_cl = icl_loss(
            tau=self.args.tau,
            ab_weight=self.args.ab_weight,
            n_view=2,
            robust_ce_q=self.args.robust_ce_q,
            robust_ce_mix=self.args.robust_ce_mix,
        )
        self.criterion_cl_joint = icls_loss(
            tau=self.args.tau,
            ab_weight=self.args.ab_weight,
            n_view=2,
            replay=self.args.replay,
            neg_cross_kg=self.args.neg_cross_kg,
            robust_ce_q=self.args.robust_ce_q,
            robust_ce_mix=self.args.robust_ce_mix,
        )
        # self.criterion_cl_joint = icls_loss(tau=self.args.tau, ab_weight=self.args.ab_weight, n_view=2,
        #                                    replay=self.args.replay, neg_cross_kg=self.args.neg_cross_kg)
        tmp = -1 * torch.ones(self.input_idx.shape[0], dtype=torch.int64).cuda()
        self.replay_matrix = torch.stack([self.input_idx, tmp], dim=1).cuda()
        self.replay_ready = 0
        self.idx_one = torch.ones(self.args.batch_size, dtype=torch.int64).cuda()
        self.idx_double = torch.cat([self.idx_one, self.idx_one]).cuda()
        self.last_num = 1000000000000
        self.VIB = MultiModalVIBFusion(num_modalities=7,input_dim=2100,latent_dim=2100)#MultiModalVIBFusion
        # self.idx_one = np.ones(self.args.batch_size, dtype=np.int64)

    def forward(self, batch,epoch, flag):
        batch = torch.as_tensor(batch, dtype=torch.int64, device=self.img_features.device)
        gph_emb, img_emb, rel_emb, att_emb, name_emb, char_emb, gat_img_emb, gat_att_emb, gat_rel_emb, gat_name_emb, gat_char_emb,joint_emb, hidden_states = self.joint_emb_generat(only_joint=False)


        gph_emb_hid, rel_emb_hid, att_emb_hid, img_emb_hid, name_emb_hid, char_emb_hid,gat_rel_emb_hid, gat_att_emb_hid, gat_img_emb_hid, gat_name_emb_hid, gat_char_emb_hid, joint_emb_hid = self.generate_hidden_emb(hidden_states)

        pair_weights = None
        if flag >1:
            vib_base = torch.zeros_like(gph_emb)
            vib_inputs = [
                gph_emb if gph_emb is not None else vib_base,
                img_emb if img_emb is not None else vib_base,
                rel_emb if rel_emb is not None else vib_base,
                att_emb if att_emb is not None else vib_base,
                gat_img_emb if gat_img_emb is not None else vib_base,
                gat_att_emb if gat_att_emb is not None else vib_base,
                char_emb if char_emb is not None else vib_base,
            ]
            entity_weights,_ =self.VIB(vib_inputs)
            pair_weights = 0.5 * (entity_weights[batch[:, 0]] + entity_weights[batch[:, 1]])
            pair_weights = pair_weights.clamp_min(self.args.robust_min_weight)
            pair_weights = pair_weights / pair_weights.mean().detach().clamp_min(1e-6)



        if self.args.replay:
            all_ent_batch = torch.cat([batch[:, 0], batch[:, 1]])
            if not self.replay_ready:
                loss_joi, l_neg, r_neg = self.criterion_cl_joint(joint_emb, batch)
            else:
                neg_l = self.replay_matrix[batch[:, 0], self.idx_one[:batch.shape[0]]]
                neg_r = self.replay_matrix[batch[:, 1], self.idx_one[:batch.shape[0]]]
                neg_l_set = set(neg_l.tolist())
                neg_r_set = set(neg_r.tolist())
                all_ent_set = set(all_ent_batch.tolist())
                neg_l_list = list(neg_l_set - all_ent_set)
                neg_r_list = list(neg_r_set - all_ent_set)
                neg_l_ipt = torch.tensor(neg_l_list, dtype=torch.int64).cuda()
                neg_r_ipt = torch.tensor(neg_r_list, dtype=torch.int64).cuda()
                loss_joi, l_neg, r_neg = self.criterion_cl_joint(joint_emb, batch, neg_l_ipt, neg_r_ipt)

            index = (
                all_ent_batch,
                self.idx_double[:batch.shape[0] * 2],
            )
            new_value = torch.cat([l_neg, r_neg]).cuda()

            self.replay_matrix = self.replay_matrix.index_put(index, new_value)
            if self.replay_ready == 0:
                num = torch.sum(self.replay_matrix < 0)
                if num == self.last_num:
                    self.replay_ready = 1
                    print("-----------------------------------------")
                    print("begin replay!")
                    print("-----------------------------------------")
                else:
                    self.last_num = num
        else:
            loss_joi = self.criterion_cl_joint(joint_emb, batch,flag)

        in_loss = self.inner_view_loss(
            gph_emb, rel_emb, att_emb, img_emb, name_emb, char_emb,
            gat_rel_emb, gat_att_emb, gat_img_emb, gat_name_emb, gat_char_emb,
            batch, flag, pair_weights=pair_weights,
        )
        out_loss = self.inner_view_loss(
            gph_emb_hid, rel_emb_hid, att_emb_hid, img_emb_hid, name_emb_hid, char_emb_hid,
            gat_rel_emb_hid, gat_att_emb_hid, gat_img_emb_hid, gat_name_emb_hid, gat_char_emb_hid,
            batch, flag, pair_weights=pair_weights,
        )
        #error_total, stats = train_step(joint_emb, batch, self.VIB)
        #loss_vib = self.criterion_cl(joint_emb_vib,batch,flag)

        # if epoch>50:
        #     loss_all = in_loss + out_loss + error_total
        # else:
        #     loss_all = loss_joi + in_loss + out_loss + error_total # +loss_joi
        if flag>1:
            loss_joi = (loss_joi * pair_weights).mean()
        loss_all = loss_joi + in_loss + out_loss#+loss_vib
        loss_dic = {"joint_Intra_modal": loss_joi.item(), "Intra_modal": in_loss.item()}
        if pair_weights is not None:
            loss_dic["pair_weight_mean"] = pair_weights.mean().item()
        output = {"loss_dic": loss_dic, "emb": joint_emb}
        return loss_all, output

    def generate_hidden_emb(self, hidden):


        gph_emb = F.normalize(hidden[:, 0, :].squeeze(1))
        rel_emb = F.normalize(hidden[:, 1, :].squeeze(1))
        att_emb = F.normalize(hidden[:, 2, :].squeeze(1))
        img_emb = F.normalize(hidden[:, 3, :].squeeze(1))
        #gat_rel_emb = F.normalize(hidden[:, 4, :].squeeze(1))
        #gat_att_emb = F.normalize(hidden[:, 5, :].squeeze(1))
        #gat_img_emb = F.normalize(hidden[:, 6, :].squeeze(1))
        gat_rel_emb, gat_att_emb,gat_img_emb =  None, None, None
        #gat_img_emb =  None
        if hidden.shape[1] >= 99:
            name_emb = F.normalize(hidden[:, 7, :].squeeze(1))
            char_emb = F.normalize(hidden[:, 8, :].squeeze(1))

            gat_name_emb = F.normalize(hidden[:, 9, :].squeeze(1))
            gat_char_emb = F.normalize(hidden[:, 10, :].squeeze(1))
            joint_emb = torch.cat([gph_emb, rel_emb, att_emb, img_emb, name_emb, char_emb, gat_rel_emb, gat_att_emb, gat_img_emb, gat_name_emb, gat_char_emb], dim=1)
        else:
            name_emb, char_emb = None, None
            gat_name_emb, gat_char_emb = None, None
            loss_name, loss_char = None, None
            joint_emb = torch.cat([gph_emb, rel_emb, att_emb, img_emb], dim=1)

        return gph_emb, rel_emb, att_emb, img_emb, name_emb, char_emb, gat_rel_emb, gat_att_emb, gat_img_emb, gat_name_emb, gat_char_emb,joint_emb

    def inner_view_loss(self, gph_emb, rel_emb, att_emb, img_emb, name_emb, char_emb, gat_rel_emb, gat_att_emb,
                        gat_img_emb, gat_name_emb, gat_char_emb, train_ill, flag, pair_weights=None):
        # pdb.set_trace()
        device = train_ill.device if torch.is_tensor(train_ill) else self.img_features.device
        zero = torch.tensor(0.0, device=device)
        loss_GCN = self._reduce_modal_loss(self.criterion_cl(gph_emb, train_ill, flag), pair_weights, flag) if gph_emb is not None else zero
        loss_rel = self._reduce_modal_loss(self.criterion_cl(rel_emb, train_ill, flag), pair_weights, flag) if rel_emb is not None else zero
        loss_att = self._reduce_modal_loss(self.criterion_cl(att_emb, train_ill, flag), pair_weights, flag) if att_emb is not None else zero
        loss_img = self._reduce_modal_loss(self.criterion_cl(img_emb, train_ill, flag), pair_weights, flag) if img_emb is not None else zero
        loss_name = self._reduce_modal_loss(self.criterion_cl(name_emb, train_ill, flag), pair_weights, flag) if name_emb is not None else zero
        loss_char = self._reduce_modal_loss(self.criterion_cl(char_emb, train_ill, flag), pair_weights, flag) if char_emb is not None else zero

        # 计算新增的损失
        loss_gat_rel = self.criterion_cl(gat_rel_emb, train_ill,flag) if gat_rel_emb is not None else 0
        loss_gat_att = self.criterion_cl(gat_att_emb, train_ill,flag) if gat_att_emb is not None else 0
        loss_gat_img = self.criterion_cl(gat_img_emb, train_ill,flag) if gat_img_emb is not None else 0
        loss_gat_name = self.criterion_cl(gat_name_emb, train_ill,flag) if gat_name_emb is not None else 0
        loss_gat_char = self.criterion_cl(gat_char_emb, train_ill,flag) if gat_char_emb is not None else 0
        loss_gat_rel = self._reduce_modal_loss(loss_gat_rel, pair_weights, flag) if gat_rel_emb is not None else zero
        loss_gat_att = self._reduce_modal_loss(loss_gat_att, pair_weights, flag) if gat_att_emb is not None else zero
        loss_gat_img = self._reduce_modal_loss(loss_gat_img, pair_weights, flag) if gat_img_emb is not None else zero
        loss_gat_name = self._reduce_modal_loss(loss_gat_name, pair_weights, flag) if gat_name_emb is not None else zero
        loss_gat_char = self._reduce_modal_loss(loss_gat_char, pair_weights, flag) if gat_char_emb is not None else zero

        total_loss = self.multi_loss_layer([
            loss_GCN, loss_rel, loss_att, loss_img, loss_name, loss_char,
            loss_gat_rel, loss_gat_att, loss_gat_img, loss_gat_name, loss_gat_char
        ])

        return total_loss

    def _reduce_modal_loss(self, loss_term, pair_weights, flag):
        if not torch.is_tensor(loss_term) or loss_term.dim() == 0:
            return loss_term
        if flag > 1 and pair_weights is not None:
            return (loss_term * pair_weights).mean()
        return loss_term.mean()

    # --------- necessary ---------------

    def joint_emb_generat(self, only_joint=True):
        gph_emb, img_emb, rel_emb, att_emb, \
            name_emb, char_emb, gat_img_emb, gat_att_emb, gat_rel_emb, gat_name_emb, gat_char_emb,joint_emb, hidden_states, weight_norm \
            = self.multimodal_encoder(self.input_idx,
                                                                                                self.adj,
                                                                                                self.img_features,
                                                                                                self.rel_features,
                                                                                                self.att_features,
                                                                                                self.name_features,
                                                                                                self.char_features)
        if only_joint:
            return joint_emb, weight_norm
        else:
            return gph_emb, img_emb, rel_emb, att_emb, name_emb, char_emb, gat_img_emb, gat_att_emb, gat_rel_emb, gat_name_emb, gat_char_emb, joint_emb, hidden_states

    # --------- share ---------------

    def _get_img_dim(self, kgs):
        if isinstance(kgs["images_list"], list):
            img_dim = kgs["images_list"][0].shape[1]
        elif isinstance(kgs["images_list"], np.ndarray) or torch.is_tensor(kgs["images_list"]):
            img_dim = kgs["images_list"].shape[1]
        return img_dim

    def Iter_new_links(self, epoch, left_non_train, final_emb, right_non_train, new_links=[]):
        if len(left_non_train) == 0 or len(right_non_train) == 0:
            return new_links
        distance_list = []
        for i in np.arange(0, len(left_non_train), 1000):
            d = pairwise_distances(final_emb[left_non_train[i:i + 1000]], final_emb[right_non_train])
            distance_list.append(d)
        distance = torch.cat(distance_list, dim=0)
        preds_l = torch.argmin(distance, dim=1).cpu().numpy().tolist()
        preds_r = torch.argmin(distance.t(), dim=1).cpu().numpy().tolist()
        del distance_list, distance, final_emb
        if (epoch + 1) % (self.args.semi_learn_step * 5) == self.args.semi_learn_step:
            new_links = [(left_non_train[i], right_non_train[p]) for i, p in enumerate(preds_l) if preds_r[p] == i]
        else:
            new_links = [(left_non_train[i], right_non_train[p]) for i, p in enumerate(preds_l) if (preds_r[p] == i) ]

        return new_links

    def data_refresh(self, logger, train_ill, test_ill_, left_non_train, right_non_train, new_links=[]):
        if len(new_links) != 0 and (len(left_non_train) != 0 and len(right_non_train) != 0):
            new_links_select = new_links
            train_ill = np.vstack((train_ill, np.array(new_links_select)))
            num_true = len([nl for nl in new_links_select if nl in test_ill_])
            # remove from left/right_non_train
            for nl in new_links_select:
                left_non_train.remove(nl[0])
                right_non_train.remove(nl[1])

            if self.args.rank == 0:
                logger.info(f"#new_links_select:{len(new_links_select)}")
                logger.info(f"train_ill.shape:{train_ill.shape}")
                logger.info(f"#true_links: {num_true}")
                logger.info(f"true link ratio: {(100 * num_true / len(new_links_select)):.1f}%")
                logger.info(f"#entity not in train set: {len(left_non_train)} (left) {len(right_non_train)} (right)")

            new_links = []
        else:
            logger.info("len(new_links) is 0")

        return left_non_train, right_non_train, train_ill, new_links
