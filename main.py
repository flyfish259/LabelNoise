import os
import os.path as osp
import re

import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, RandomSampler
from torch.cuda.amp import GradScaler, autocast
from datetime import datetime
from easydict import EasyDict as edict
from tqdm import tqdm
import pdb
import pprint
import json
import pickle
from collections import defaultdict

from config import cfg
from torchlight import initialize_exp, set_seed, get_dump_path
from src.data import load_data, Collator_base, EADataset
from src.utils import set_optim, Loss_log, pairwise_distances, csls_sim
from model import SGMEA
from src.distributed_utils import init_distributed_mode, dist_pdb, is_main_process, reduce_value, cleanup
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import torch.nn.functional as F
import scipy
import gc
import copy


class Runner:
    def __init__(self, args, writer=None, logger=None, rank=0):
        self.stage = None
        self.datapath = edict()
        self.datapath.log_dir = get_dump_path(args)
        self.datapath.model_dir = os.path.join(self.datapath.log_dir, 'model')
        self.rank = rank
        self.args = args
        self.writer = writer
        self.logger = logger
        self.scaler = GradScaler()
        self.model_list = []
        set_seed(args.random_seed)
        self.data_init()
        self.model_choise()
        set_seed(args.random_seed)
        self.data_grad = []

        if self.args.only_test:
            self.dataloader_init(test_set=self.test_set)
        else:
            self.dataloader_init(train_set=self.train_set, eval_set=self.eval_set, test_set=self.test_set)
            if self.args.dist:
                self.model_sync()
            else:
                self.model_list = [self.model]
            if self.args.il:
                assert self.args.il_start < self.args.epoch
                train_epoch_1_stage = self.args.il_start
            else:
                train_epoch_1_stage = self.args.epoch
            self.optim_init(self.args, total_epoch=train_epoch_1_stage)

    def model_sync(self):
        folder = osp.join(self.args.data_path, "tmp")
        if not os.path.exists(folder):
            os.makedirs(folder)
        checkpoint_path = osp.join(folder, "initial_weights.pt")
        if self.rank == 0:
            torch.save(self.model.state_dict(), checkpoint_path)
        dist.barrier()
        self.model = self._model_sync(self.model, checkpoint_path)

    def _model_sync(self, model, checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=self.args.device))
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).to(self.args.device)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[self.args.gpu], find_unused_parameters=True)
        self.model_list.append(model)
        model = model.module
        return model

    def model_choise(self):
        assert self.args.model_name in ["EVA", "MCLEA", "MSNEA", "SGMEA"]
        if self.args.model_name == "SGMEA":
            self.model = SGMEA(self.KGs, self.args)

        self.model = self._load_model(self.model, model_name=self.args.model_name_save)

        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"total params num: {total_params}")

    def optim_init(self, opt, total_step=None, total_epoch=None, accumulation_step=None):
        step_per_epoch = len(self.train_dataloader)
        if total_epoch is not None:
            opt.total_steps = int(step_per_epoch * total_epoch)
        else:
            opt.total_steps = int(step_per_epoch * opt.epoch) if total_step is None else int(total_step)
        opt.warmup_steps = int(opt.total_steps * 0.15)

        if self.rank == 0 and total_step is None:
            self.logger.info(f"warmup_steps: {opt.warmup_steps}")
            self.logger.info(f"total_steps: {opt.total_steps}")
            self.logger.info(f"weight_decay: {opt.weight_decay}")
        freeze_part = []

        self.optimizer, self.scheduler = set_optim(opt, self.model_list, freeze_part, accumulation_step)

    def data_init(self):
        self.KGs, self.non_train, self.train_set, self.eval_set, self.test_set, self.test_ill_ = load_data(self.logger, self.args)
        self.train_ill = self.train_set.data
        eval_pairs = self.eval_set.data if hasattr(self.eval_set, "data") else self.eval_set
        self.eval_left = torch.LongTensor(eval_pairs[:, 0].squeeze()).cuda()
        self.eval_right = torch.LongTensor(eval_pairs[:, 1].squeeze()).cuda()
        if self.test_set is not None:
            test_pairs = self.test_set.data if hasattr(self.test_set, "data") else self.test_set
            self.test_left = torch.LongTensor(test_pairs[:, 0].squeeze()).cuda()
            self.test_right = torch.LongTensor(test_pairs[:, 1].squeeze()).cuda()

        self.eval_sampler = None
        if self.args.dist and not self.args.only_test:
            self.train_sampler = torch.utils.data.distributed.DistributedSampler(self.train_set)
            self.eval_sampler = torch.utils.data.distributed.DistributedSampler(self.eval_set)
            if self.test_set is not None:
                self.test_sampler = torch.utils.data.distributed.DistributedSampler(self.test_set)

    def dataloader_init(self, train_set=None, eval_set=None, test_set=None):
        bs = self.args.batch_size
        collator = Collator_base(self.args)
        if self.args.dist and not self.args.only_test:
            self.args.workers = min([os.cpu_count(), self.args.batch_size, self.args.workers])
            if train_set is not None:
                self.train_dataloader = self._dataloader_dist(train_set, self.train_sampler, bs, collator)
            if test_set is not None:
                self.test_dataloader = self._dataloader_dist(test_set, self.test_sampler, bs, collator)
            if eval_set is not None:
                self.eval_dataloader = self._dataloader_dist(eval_set, self.eval_sampler, bs, collator)
        else:
            self.args.workers = min([os.cpu_count(), self.args.batch_size, self.args.workers])
            if train_set is not None:
                self.train_dataloader = self._dataloader(train_set, bs, collator)
            if test_set is not None:
                self.test_dataloader = self._dataloader(test_set, bs, collator)
            if eval_set is not None:
                self.eval_dataloader = self._dataloader(eval_set, bs, collator)

    def _dataloader_dist(self, train_set, train_sampler, batch_size, collator):
        train_dataloader = DataLoader(
            train_set,
            sampler=train_sampler,
            pin_memory=True,
            num_workers=self.args.workers,
            persistent_workers=True,  # True
            drop_last=True,
            batch_size=batch_size,
            collate_fn=collator
        )
        return train_dataloader

    def _dataloader(self, train_set, batch_size, collator):
        train_dataloader = DataLoader(
            train_set,
            num_workers=self.args.workers,
            persistent_workers=True,  # True
            shuffle=(self.args.only_test == 0),
            # drop_last=(self.args.only_test == 0),
            drop_last=False,
            batch_size=batch_size,
            collate_fn=collator
        )
        return train_dataloader

    def run(self):
        self.loss_log = Loss_log()
        self.curr_loss = 0.
        self.lr = self.args.lr
        self.curr_loss_dic = defaultdict(float)
        self.weight = [1, 1, 1, 1, 1, 1]
        self.loss_weight = [1, 1]
        self.loss_item = 99999.
        self.step = 1
        self.epoch = 0
        self.new_links = []
        self.best_model_wts = None

        self.best_mrr = 0
        self.stage3_restarted = False

        self.early_stop_init = 1000
        self.early_stop_count = self.early_stop_init
        self.stage = 0
        start_epoch = 0
        if self.args.model_name_save:
            basename = os.path.basename(self.args.model_name_save)
            # 提取开头的数字部分
            match = re.match(r'^(\d+)', basename)
            if match:
                start_epoch = int(match.group(1))+1
                print(f"Resuming from epoch {start_epoch}")


        with tqdm(total=self.args.epoch) as _tqdm:

            for i in range(start_epoch,self.args.epoch):

                # _tqdm.set_description(f'Train | epoch {i} Loss {self.loss_log.get_loss():.5f} Acc {self.loss_log.get_acc()*100:.3f}%')
                if self.args.dist and not self.args.only_test:
                    self.train_sampler.set_epoch(i)
                # -------------------------------
                self.epoch = i
                self.flag = 0
                if self.args.il and (self.epoch == self.args.il_start and self.stage == 0) or (self.early_stop_count <= 0 and self.epoch <= self.args.il_start):
                    if self.early_stop_count <= 0:
                        logger.info(f"Early stop in epoch {self.epoch}... Begin iteration....")
                    self.stage = 1
                    self.early_stop_init = 2000
                    self.early_stop_count = self.early_stop_init

                    self.eval_epoch = 1

                    self.step = 1
                    self.args.lr = self.args.lr / 5
                    self.optim_init(self.args, total_epoch=(self.args.epoch - self.args.il_start) * 3)
                    if self.best_model_wts is not None:
                        self.logger.info("load from the best model before IL... ")
                        self.model.load_state_dict(self.best_model_wts)
                    name = self._save_name_define()
                    self.test(save_name=f"{name}_test_ep{self.args.epoch}_no_iter")
                    if self.rank == 0:
                        if not self.args.only_test and self.args.save_model:
                            self._save_model(self.model, input_name=f"{name}_non_iter")

                if self.stage == 1 and (self.epoch + 1) % self.args.semi_learn_step == 0 and self.args.il:
                    self.il_for_ea()

                if self.stage == 1 and (self.epoch + 1) % (self.args.semi_learn_step * 10) == 0 and len(self.new_links) != 0 and self.args.il:
                    self.il_for_data_ref()
                    #todo

                if  self.args.fine_tuning>self.epoch>self.args.warm_up:#22 240>self.epoch>22
                    correct_data, uncert_data, _, merged_data, data_len_sec = self._build_stage_pairs(
                        include_uncert=bool(self.args.stage12_use_uncert)
                    )
                    train_simple_ill = np.array(
                        [[k, v] for k, v in merged_data.items()],
                        dtype=np.int32
                    )
                    self.seed_error(train_simple_ill)
                    self.stage = 1
                elif self.args.noise_detect>self.epoch>=self.args.fine_tuning:  #260>self.epoch>=240
                    correct_data, uncert_data, _, merged_data, data_len_sec = self._build_stage_pairs(
                        include_uncert=bool(self.args.stage12_use_uncert)
                    )
                    train_simple_ill = np.array(
                        [[k, v] for k, v in merged_data.items()],
                        dtype=np.int32
                    )
                    self.seed_error(train_simple_ill)
                    self.stage = 2
                elif self.epoch>=self.args.noise_detect:
                    correct_data, uncert_data, stage3_data, merged_data, data_len_sec = self._build_stage_pairs(
                        include_uncert=bool(self.args.stage12_use_uncert),
                        extra_filename="corrects_data.pkl",
                    )
                    train_simple_ill = np.array(
                        [[k, v] for k, v in merged_data.items()],
                        dtype=np.int32
                    )
                    self.train_ill = train_simple_ill

                    self.seed_error(train_simple_ill)
                    if self.stage != 3:  # 只在首次切入 stage 3 时重启
                        self.stage = 3
                        self.step = 1

                        # 你可以单独给 stage 3 一个学习率
                        self.args.lr = 5e-4
                        # 重新初始化 optimizer + scheduler
                        # 这一步就会把 AdamW 的动量状态清空
                        remain_epoch = self.args.epoch - self.epoch
                        self.optim_init(self.args, total_epoch=remain_epoch)

                        self.stage3_restarted = True
                    else:
                        self.stage = 3
                else:
                    data_len_sec = [len(self.train_ill)]
                    self.stage = 0

                self.train(_tqdm, data_len_sec)
                self.loss_log.update(self.curr_loss)
                self.loss_item = self.loss_log.get_loss()
                _tqdm.set_description(f'Train | Stege {self.stage}  | Ep [{self.epoch}/{self.args.epoch}] Step [{self.step}/{self.args.total_steps}] LR [{self.lr:.5f}] Loss {self.loss_log.get_loss():.5f} ')
                self.update_loss_log()
                if (i + 1) % self.args.eval_epoch == 0:
                    self.eval(stage=self.stage)
                _tqdm.update(1)
                if self.stage == 1 and self.early_stop_count <= 0:
                    logger.info(f"Early stop in epoch {self.epoch}")
                    break



        name = self._save_name_define()
        if self.best_model_wts is not None:
            self.logger.info("load from the best model before final testing ... ")
            self.model.load_state_dict(self.best_model_wts)
        self.test(save_name=f"{name}_test_ep{self.args.epoch}")

        if self.rank == 0:
            self.logger.info(f"min loss {self.loss_log.get_min_loss()}")
            if not self.args.only_test and self.args.save_model:
                self._save_model(self.model, input_name=name)

    def il_for_ea(self):
        with torch.no_grad():
            if self.args.model_name in ["SGMEA"]:
                final_emb, weight_norm = self.model.joint_emb_generat()
            else:
                final_emb = self.model.joint_emb_generat()
            final_emb = F.normalize(final_emb)
            self.new_links = self.model.Iter_new_links(self.epoch, list(set(self.KGs['left_ents'])-set(self.train_ill[:,0])), final_emb, list(set(self.KGs['right_ents'])-set(self.train_ill[:,1])), new_links=self.new_links)
            if (self.epoch + 1) % (self.args.semi_learn_step * 5) == 0:
                self.logger.info(f"[epoch {self.epoch}] #links in candidate set: {len(self.new_links)}")

    def il_for_data_ref(self):
        self.non_train["left"], self.non_train["right"], self.train_ill, self.new_links = self.model.data_refresh(
            self.logger, self.train_ill, self.test_ill_, self.non_train["left"], self.non_train["right"], new_links=self.new_links)
        set_seed(self.args.random_seed)
        self.train_set = EADataset(self.train_ill)
        self.dataloader_init(train_set=self.train_set)
        # one time train

    def seed_error(self,train_simple_ill):

        self.train_simple_set = EADataset(train_simple_ill)
        self.dataloader_init(train_set=self.train_simple_set)

    def _robust_standardize(self, values):
        values = np.asarray(values, dtype=np.float32)
        if values.size == 0:
            return values
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        scale = 1.4826 * mad if mad > 1e-6 else max(values.std(), 1e-6)
        return (values - median) / scale

    def _otsu_threshold(self, scores, bins=128):
        scores = np.asarray(scores, dtype=np.float32)
        if scores.size == 0:
            return 0.0
        score_min = float(scores.min())
        score_max = float(scores.max())
        if abs(score_max - score_min) < 1e-8:
            return score_min

        hist, bin_edges = np.histogram(scores, bins=bins, range=(score_min, score_max))
        hist = hist.astype(np.float64)
        prob = hist / max(hist.sum(), 1.0)
        centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

        omega = np.cumsum(prob)
        mu = np.cumsum(prob * centers)
        mu_total = mu[-1]
        denom = omega * (1.0 - omega)
        sigma_b = np.zeros_like(denom)
        valid = denom > 1e-12
        sigma_b[valid] = ((mu_total * omega[valid] - mu[valid]) ** 2) / denom[valid]
        best_idx = int(np.argmax(sigma_b))
        return float(centers[best_idx])

    def _load_stage_seed_sets(self):
        seeds = {}
        for name in ["correct", "error"]:
            path = osp.join(self.args.project_dir, f"{name}_data.pkl")
            if osp.exists(path):
                with open(path, "rb") as f:
                    seeds[name] = pickle.load(f)
            else:
                seeds[name] = {}
        return seeds

    def _load_pair_dict(self, filename):
        path = osp.join(self.args.project_dir, filename)
        if osp.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
        return {}

    def _build_stage_pairs(self, include_uncert=False, extra_filename=None):
        correct_data = self._load_pair_dict("correct_data.pkl")
        merged_data = dict(correct_data)
        data_lens = [len(correct_data)] if len(correct_data) else []

        uncert_data = {}
        if include_uncert:
            uncert_data = self._load_pair_dict("uncert_data.pkl")
            if len(uncert_data):
                merged_data.update(uncert_data)
                data_lens.append(len(uncert_data))

        extra_data = {}
        if extra_filename is not None:
            extra_data = self._load_pair_dict(extra_filename)
            if len(extra_data):
                merged_data.update(extra_data)
                data_lens.append(len(extra_data))

        return correct_data, uncert_data, extra_data, merged_data, (data_lens if len(data_lens) else [0])

    @staticmethod
    def _distance_margin(sorted_values):
        if len(sorted_values) < 2:
            return 0.0
        best = float(sorted_values[0].item())
        second = float(sorted_values[1].item())
        return float((second - best) / (abs(second) + 1e-8))

    @staticmethod
    def _is_mutual_match(distance, row_idx, col_idx):
        reverse_idx = int(torch.argmin(distance[:, col_idx]).item())
        return reverse_idx == row_idx

    def _search_balanced_threshold(self, pos_scores, neg_scores):
        pos_scores = np.asarray(pos_scores, dtype=np.float32)
        neg_scores = np.asarray(neg_scores, dtype=np.float32)
        candidates = np.unique(
            np.concatenate([
                np.quantile(pos_scores, np.linspace(0.05, 0.95, 25)),
                np.quantile(neg_scores, np.linspace(0.05, 0.95, 25)),
                np.array([(np.median(pos_scores) + np.median(neg_scores)) / 2.0], dtype=np.float32),
            ])
        )
        best_threshold = float(candidates[0])
        best_score = -1.0
        for threshold in candidates:
            tpr = float((pos_scores >= threshold).mean())
            tnr = float((neg_scores < threshold).mean())
            balanced_acc = 0.5 * (tpr + tnr)
            if balanced_acc > best_score:
                best_score = balanced_acc
                best_threshold = float(threshold)
        return best_threshold, best_score

    def _build_auto_confidence(self, entity_weights, test_left, distance):
        test_left_np = test_left.cpu().numpy() if torch.is_tensor(test_left) else np.asarray(test_left)
        entity_weight_np = entity_weights.detach().cpu().numpy()

        vib_scores = entity_weight_np[test_left_np]
        assigned_scores = []
        best_gap_scores = []
        for idx in range(len(test_left_np)):
            row = distance[idx, :]
            values, _ = torch.sort(row, descending=False)
            assigned_value = float(row[idx].item())
            best_value = float(values[0].item())
            assigned_scores.append(-assigned_value)
            best_gap_scores.append(-(assigned_value - best_value))

        vib_scores = self._robust_standardize(vib_scores)
        assigned_scores = self._robust_standardize(np.asarray(assigned_scores, dtype=np.float32))
        best_gap_scores = self._robust_standardize(np.asarray(best_gap_scores, dtype=np.float32))
        confidence_scores = 0.6 * vib_scores + 0.2 * assigned_scores + 0.2 * best_gap_scores
        return test_left_np, confidence_scores

    def _auto_confidence_threshold(self, entity_ids, confidence_scores):
        seeds = self._load_stage_seed_sets()
        correct_ids = set(seeds["correct"].keys())
        error_ids = set(seeds["error"].keys())

        pos_scores = []
        neg_scores = []
        for entity_id, score in zip(entity_ids, confidence_scores):
            if entity_id in correct_ids and entity_id not in error_ids:
                pos_scores.append(float(score))
            elif entity_id in error_ids and entity_id not in correct_ids:
                neg_scores.append(float(score))

        scores = np.asarray(confidence_scores, dtype=np.float32)
        source = "otsu"
        balanced_acc = None
        flipped = False
        min_seed_num = 32
        keep_ratio = float(np.clip(self.args.stage3_target_keep, 0.05, 0.98))

        if len(pos_scores) >= min_seed_num and len(neg_scores) >= min_seed_num:
            pos_scores = np.asarray(pos_scores, dtype=np.float32)
            neg_scores = np.asarray(neg_scores, dtype=np.float32)
            if np.median(pos_scores) < np.median(neg_scores):
                scores = -scores
                pos_scores = -pos_scores
                neg_scores = -neg_scores
                flipped = True
            threshold, balanced_acc = self._search_balanced_threshold(pos_scores, neg_scores)
            source = "seed_balanced"
        else:
            threshold = self._otsu_threshold(scores)

        relaxed_threshold = float(np.quantile(scores, max(0.0, 1.0 - keep_ratio)))
        high_threshold = min(float(threshold), relaxed_threshold)
        score_std = float(np.std(scores)) if scores.size > 1 else 1.0
        band = max(float(self.args.stage3_uncert_band) * max(score_std, 1e-3), 1e-4)
        low_threshold = high_threshold - band

        stats = {
            "source": source,
            "threshold": float(high_threshold),
            "threshold_strict": float(threshold),
            "threshold_relaxed": float(relaxed_threshold),
            "threshold_low": float(low_threshold),
            "seed_pos": len(pos_scores),
            "seed_neg": len(neg_scores),
            "balanced_acc": balanced_acc,
            "flipped": flipped,
            "target_keep": keep_ratio,
            "band": band,
        }
        return scores, low_threshold, high_threshold, stats

    def _save_name_define(self):
        prefix = ""
        if self.args.dist:
            prefix = f"dist_{prefix}"
        if self.args.il:
            prefix = f"il{self.args.epoch-self.args.il_start}_b{self.args.il_start}_{prefix}"
        name = f'{self.args.exp_id}_{prefix}'
        return name





    def train(self, _tqdm,data_len_sec):
        self.model.train()
        curr_loss = 0.
        self.loss_log.acc_init()
        accumulation_steps = self.args.accumulation_steps
        # torch.cuda.empty_cache()
        data_load = np.concatenate([it for it in self.train_dataloader])

        start_idx = 0  # 设置一个起始游标

        chunk_size = 3500
        for it in range(len(data_len_sec)):
            end_idx = start_idx + data_len_sec[it]
            # 当前这一段的数据
            section_data = data_load[start_idx:end_idx]
            # 再按 3500 分块
            for sub_start in range(0, len(section_data), chunk_size):
                sub_end = sub_start + chunk_size
                batch = section_data[sub_start:sub_end]
                loss, output = self.model(batch,self.epoch,self.stage)
                loss = loss / accumulation_steps

                self.scaler.scale(loss).backward()
                if self.args.dist:
                    loss = reduce_value(loss, average=True)
                self.step += 1
                if not self.args.dist or is_main_process():
                    curr_loss += loss.item()
                    self.output_statistic(loss, output)

                if self.step % accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    for model in self.model_list:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.clip)
                    scale = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    skip_lr_sched = (scale > self.scaler.get_scale())
                    if not skip_lr_sched:
                        self.scheduler.step()

                    if not self.args.dist or is_main_process():
                        self.lr = self.scheduler.get_last_lr()[-1]
                        self.writer.add_scalars("lr", {"lr": self.lr}, self.step)
                    for model in self.model_list:
                        model.zero_grad(set_to_none=True)

                if self.args.dist:
                    torch.cuda.synchronize(self.args.device)
                start_idx = end_idx
        return curr_loss

    def output_statistic(self, loss, output):
        self.curr_loss += loss.item()
        if output is None:
            return
        for key in output['loss_dic'].keys():
            self.curr_loss_dic[key] += output['loss_dic'][key]
        if 'weight' in output and output['weight'] is not None:
            self.weight = output['weight']
        if 'loss_weight' in output and output['loss_weight'] is not None:
            self.loss_weight = output['loss_weight']

    def update_loss_log(self):
        vis_dict = {"train_loss": self.curr_loss}
        vis_dict.update(self.curr_loss_dic)
        self.writer.add_scalars("loss", vis_dict, self.step)

        if self.weight is not None:
            weight_dic = {}
            weight_dic["img"] = self.weight[0]
            weight_dic["attr"] = self.weight[1]
            weight_dic["rel"] = self.weight[2]
            weight_dic["graph"] = self.weight[3]
            if self.args.w_name or self.args.w_char:
                weight_dic["name"] = self.weight[4]
                weight_dic["char"] = self.weight[5]
            self.writer.add_scalars("modal_weight", weight_dic, self.step)

        if self.loss_weight is not None and self.loss_weight != [1, 1]:
            weight_dic = {}
            weight_dic["mask"] = 1 / (self.loss_weight[0]**2)
            weight_dic["kpi"] = 1 / (self.loss_weight[1]**2)
            self.writer.add_scalars("loss_weight", weight_dic, self.step)

        self.curr_loss = 0.
        for key in self.curr_loss_dic:
            self.curr_loss_dic[key] = 0.

    def eval(self, stage, last_epoch=False, save_name=""):
        test_left = self.eval_left
        test_right = self.eval_right
        self.model.eval()
        self._test(test_left, test_right, last_epoch=last_epoch, save_name=save_name)
        if stage == 0:
            self._test_t(self.train_ill[:, 0], self.train_ill[:, 1], last_epoch=last_epoch, save_name=save_name)
            if self.epoch == self.args.warm_up-1:
                self._save_model(self.model, input_name=f"{self.args.warm_up-1}_stageI")
        elif stage == 1:
            if self.epoch == self.args.fine_tuning:
                self._save_model(self.model, input_name=f"{self.args.fine_tuning}_stageI")
        elif stage == 2:
                self.il_for_ea()
                self._test_s(np.array(self.new_links)[:,0], np.array(self.new_links)[:,1], last_epoch=last_epoch, save_name=save_name)
        #todo
        # self.il_for_ea()
        # self._test_s(np.array(self.new_links)[:,0], np.array(self.new_links)[:,1], last_epoch=last_epoch, save_name=save_name)
            # (torch.tensor(self.train_ill[:, 0]), torch.tensor(self.train_ill[:, 1]), last_epoch=last_epoch,
            #         save_name=save_name)
        #self._test_t(self.train_ill[:, 0], self.train_ill[:, 1], last_epoch=last_epoch, save_name=save_name)

    # one time test
    def test(self, save_name="", last_epoch=True):
        if self.test_set is None:
            test_left = self.eval_left
            test_right = self.eval_right
        else:
            test_left = self.test_left
            test_right = self.test_right
        self.model.eval()
        self.logger.info(" --------------------- Test result --------------------- ")
        self._test(test_left, test_right, last_epoch=last_epoch, save_name=save_name)

    def _test_s(self, test_left, test_right, last_epoch=False, save_name="", loss=None):
        with torch.no_grad():
            w_normalized = None
            if self.args.model_name in ["SGMEA"]:
                gph_emb, img_emb, rel_emb, att_emb, name_emb, char_emb, gat_img_emb, gat_att_emb, gat_rel_emb, gat_name_emb, gat_char_emb, final_emb, hidden_states = self.model.joint_emb_generat(
                    only_joint=False)
                entity_weights,_ = self.model.VIB(
                    [gph_emb, img_emb, rel_emb, att_emb, gat_img_emb, gat_att_emb, char_emb])
            else:
                final_emb = self.model.joint_emb_generat()
                weight_norm = None
            final_emb = F.normalize(final_emb)

        # pdb.set_trace()
        top_k = [1, 10, 50]
        acc_l2r = np.zeros((len(top_k)), dtype=np.float32)
        acc_r2l = np.zeros((len(top_k)), dtype=np.float32)
        test_total, test_loss, mean_l2r, mean_r2l, mrr_l2r, mrr_r2l = 0, 0., 0., 0., 0., 0.
        if self.args.distance == 2:
            distance = pairwise_distances(final_emb[test_left], final_emb[test_right])
        elif self.args.distance == 1:
            distance = torch.FloatTensor(scipy.spatial.distance.cdist(
                final_emb[test_left].cpu().data.numpy(),
                final_emb[test_right].cpu().data.numpy(), metric="cityblock"))
        if self.args.csls is True:
            distance = 1 - csls_sim(1 - distance, self.args.csls_k)
        correct_data = {}
        uncert_data = {}
        error_data = {}
        test_left_np, confidence_scores = self._build_auto_confidence(entity_weights, test_left, distance)
        confidence_scores, low_threshold, high_threshold, threshold_stats = self._auto_confidence_threshold(test_left_np, confidence_scores)
        if self.rank == 0:
            threshold_msg = (
                f"Stage-III auto threshold | source={threshold_stats['source']} "
                f"thr_high={threshold_stats['threshold']:.4f} thr_low={threshold_stats['threshold_low']:.4f} "
                f"seed_pos={threshold_stats['seed_pos']} seed_neg={threshold_stats['seed_neg']} "
                f"keep={threshold_stats['target_keep']:.2f} flipped={threshold_stats['flipped']}"
            )
            if threshold_stats["balanced_acc"] is not None:
                threshold_msg += f" balanced_acc={threshold_stats['balanced_acc']:.4f}"
            self.logger.info(threshold_msg)
        # 1. 连续读取三个字典文件
        # with open(base_path + "error_data.pkl", "rb") as f:
        #     error_data = pickle.load(f)
        # with open(base_path + "uncert_data.pkl", "rb") as f:
        #     uncert_data = pickle.load(f)
        if last_epoch:
            to_write = []
            test_right_np = test_right.cpu().numpy()
            to_write.append(["idx", "rank", "query_id", "gt_id", "ret1", "ret2", "ret3", "v1", "v2", "v3", "confidence"])
        for idx in range(test_left.shape[0]):
            values, indices = torch.sort(distance[idx, :], descending=False)
            rank = (indices == idx).nonzero(as_tuple=False).squeeze().item()
            best_col = int(indices[0].item())
            mutual_best = self._is_mutual_match(distance, idx, best_col)
            margin = self._distance_margin(values)
            score = float(confidence_scores[idx])
            if score >= high_threshold or (rank == 0 and mutual_best) or (
                rank < max(1, int(self.args.stage3_promote_topk)) and margin >= self.args.warmup_margin_thr
            ):
                correct_data[int(test_left[idx])] = int(test_right[idx])
            elif score >= low_threshold or rank < max(3, int(self.args.stage3_promote_topk) + 2):
                uncert_data[int(test_left[idx])] = int(test_right[idx])
            else:
                error_data[int(test_left[idx])] = int(test_right[idx])
            mean_l2r += (rank + 1)
            mrr_l2r += 1.0 / (rank + 1)
            for i in range(len(top_k)):
                if rank < top_k[i]:
                    acc_l2r[i] += 1
            if last_epoch:
                indices = indices.cpu().numpy()
                to_write.append([idx, rank, test_left_np[idx], test_right_np[idx], test_right_np[indices[0]],
                                 test_right_np[indices[1]],
                                 test_right_np[indices[2]], round(values[0].item(), 4), round(values[1].item(), 4),
                                 round(values[2].item(), 4), round(float(confidence_scores[idx]), 4)])
        train_data = dict(self.KGs['ills'])
        error_len = 0
        uncert_len = 0
        correct_len = 0
        for it in error_data.keys():
            if it not in train_data.keys() or error_data[it] != train_data[it]:
                error_len += 1
        for it in uncert_data.keys():
            if it not in train_data.keys() or uncert_data[it] != train_data[it]:
                uncert_len += 1
        for it in correct_data.keys():
            if it not in train_data.keys() or  correct_data[it] != train_data[it]:
                correct_len += 1
        # with open("corrects_data.pkl", "wb") as f:
        #         pickle.dump(error_data, f)
        #     with open("error_data.pkl", "wb") as f:
        #         pickle.dump(error_data, f)
        # print(torch.topk(entity_weights, 10000)[0][-1],entity_weights[list(self.train_ill[:,0])+list(self.train_ill[:,1])].max())
        print(f'correct_data len: {len(correct_data)}, correct error len: {correct_len}\n')
        print(f'uncert_data len: {len(uncert_data)}, uncert error len: {uncert_len}\n')
        print(f'error_data len: {len(error_data)}, error error len: {error_len}\n')
        if self.epoch ==self.args.noise_detect-1:  #259
            with open("corrects_data.pkl", "wb") as f:
                stage3_accept_data = dict(correct_data)
                if self.args.stage3_use_uncert:
                    stage3_accept_data.update(uncert_data)
                pickle.dump(stage3_accept_data, f)
            with open("stage3_uncert_data.pkl", "wb") as f:
                pickle.dump(uncert_data, f)
            with open("stage3_error_data.pkl", "wb") as f:
                pickle.dump(error_data, f)
        # with open("corrects_data.pkl", "wb") as f:
        #     pickle.dump(correct_data, f)
        # with open("uncert_data.pkl", "wb") as f:
        #     pickle.dump(uncert_data, f)
        # with open("error_data.pkl", "wb") as f:
        #     pickle.dump(error_data, f)


    def _test_t(self, test_left, test_right, last_epoch=False, save_name="", loss=None):
        with torch.no_grad():
            w_normalized = None
            if self.args.model_name in ["SGMEA"]:
                final_emb, weight_norm = self.model.joint_emb_generat()
            else:
                final_emb = self.model.joint_emb_generat()
                weight_norm = None
            final_emb = F.normalize(final_emb)

        # pdb.set_trace()
        top_k = [1, 10, 50]
        acc_l2r = np.zeros((len(top_k)), dtype=np.float32)
        acc_r2l = np.zeros((len(top_k)), dtype=np.float32)
        test_total, test_loss, mean_l2r, mean_r2l, mrr_l2r, mrr_r2l = 0, 0., 0., 0., 0., 0.
        if self.args.distance == 2:
            distance = pairwise_distances(final_emb[test_left], final_emb[test_right])
        elif self.args.distance == 1:
            distance = torch.FloatTensor(scipy.spatial.distance.cdist(
                final_emb[test_left].cpu().data.numpy(),
                final_emb[test_right].cpu().data.numpy(), metric="cityblock"))
        if self.args.csls is True:
            distance = 1 - csls_sim(1 - distance, self.args.csls_k)



        correct_data = {}
        uncert_data = {}
        error_data = {}

        for idx in range(test_left.shape[0]):
            values, indices = torch.sort(distance[idx, :], descending=False)
            rank = (indices == idx).nonzero(as_tuple=False).squeeze().item()
            best_col = int(indices[0].item())
            mutual_best = self._is_mutual_match(distance, idx, best_col)
            margin = self._distance_margin(values)
            promote_topk = max(1, int(self.args.warmup_promote_topk))
            uncert_topk = max(promote_topk + 1, int(self.args.warmup_uncert_topk))
            if rank == 0 and (mutual_best or margin >= self.args.warmup_margin_thr):
                correct_data[int(test_left[idx])] = int(test_right[idx])
            elif rank < uncert_topk:
                uncert_data[int(test_left[idx])] = int(test_right[idx])
            else:
                error_data[int(test_left[idx])] = int(test_right[idx])
        train_data = dict(self.KGs['ills'])
        error_len = 0
        uncert_len = 0
        correct_len = 0
        for it in error_data.keys():
            if it not in train_data.keys() or error_data[it] != train_data[it]:
                error_len += 1
        for it in uncert_data.keys():
            if it not in train_data.keys() or uncert_data[it] != train_data[it]:
                uncert_len += 1
        for it in correct_data.keys():
            if it not in train_data.keys() or correct_data[it] != train_data[it]:
                correct_len += 1
        if self.epoch ==self.args.warm_up:
            with open("correct_data.pkl", "wb") as f:
                pickle.dump(correct_data, f)
            with open("uncert_data.pkl", "wb") as f:
                pickle.dump(uncert_data, f)
            with open("error_data.pkl", "wb") as f:
                pickle.dump(error_data, f)
        print(f'correct_data len: {len(correct_data)}, correct error len: {correct_len}\n')
        print(f'uncert_data len: {len(uncert_data)}, uncert error len: {uncert_len}\n')
        print(f'error_data len: {len(error_data)}, error error len: {error_len}\n')


    def _test(self, test_left, test_right, last_epoch=False, save_name="", loss=None):
        with torch.no_grad():
            w_normalized = None
            if self.args.model_name in ["SGMEA"]:
                final_emb, weight_norm = self.model.joint_emb_generat()

            else:
                final_emb = self.model.joint_emb_generat()
                weight_norm = None
            final_emb = F.normalize(final_emb)

        # pdb.set_trace()
        top_k = [1, 5,10, 50]
        acc_l2r = np.zeros((len(top_k)), dtype=np.float32)
        acc_r2l = np.zeros((len(top_k)), dtype=np.float32)
        test_total, test_loss, mean_l2r, mean_r2l, mrr_l2r, mrr_r2l = 0, 0., 0., 0., 0., 0.
        if self.args.distance == 2:
            distance = pairwise_distances(final_emb[test_left], final_emb[test_right])
        elif self.args.distance == 1:
            distance = torch.FloatTensor(scipy.spatial.distance.cdist(
                final_emb[test_left].cpu().data.numpy(),
                final_emb[test_right].cpu().data.numpy(), metric="cityblock"))
        if self.args.csls is True:
            distance = 1 - csls_sim(1 - distance, self.args.csls_k)

        if last_epoch:
            to_write = []
            test_left_np = test_left.cpu().numpy()
            test_right_np = test_right.cpu().numpy()
            to_write.append(["idx", "rank", "query_id", "gt_id", "ret1", "ret2", "ret3", "v1", "v2", "v3"])
        for idx in range(test_left.shape[0]):
            values, indices = torch.sort(distance[idx, :], descending=False)
            rank = (indices == idx).nonzero(as_tuple=False).squeeze().item()
            mean_l2r += (rank + 1)
            mrr_l2r += 1.0 / (rank + 1)
            for i in range(len(top_k)):
                if rank < top_k[i]:
                    acc_l2r[i] += 1
            if last_epoch:
                indices = indices.cpu().numpy()
                to_write.append([idx, rank, test_left_np[idx], test_right_np[idx], test_right_np[indices[0]], test_right_np[indices[1]],
                                 test_right_np[indices[2]], round(values[0].item(), 4), round(values[1].item(), 4), round(values[2].item(), 4)])
        if last_epoch:
            import csv
            if save_name == "":
                save_name = self.args.model_name
            save_pred_path = osp.join(self.args.data_path, self.args.model_name, f"{save_name}_pred")
            os.makedirs(save_pred_path, exist_ok=True)
            with open(osp.join(save_pred_path, f"{self.args.model_name}_{self.args.data_choice}_{self.args.data_split}_{self.args.data_rate}_ep{self.args.il_start}_pred.txt"), "w") as f:
                wr = csv.writer(f, dialect='excel')
                wr.writerows(to_write)
            if w_normalized is not None:
                with open(osp.join(save_pred_path, f"{self.args.model_name}_{self.args.data_choice}_{self.args.data_split}_{self.args.data_rate}_ep{self.args.il_start}_wight.json"), "w") as fp:
                    json.dump(w_normalized.cpu().tolist(), fp)
            if weight_norm is not None:
                wight_dic = {"all": weight_norm.cpu(), "left": weight_norm[test_left].cpu(), "right": weight_norm[test_right].cpu()}
                with open(osp.join(save_pred_path, f"{self.args.model_name}_{self.args.data_choice}_{self.args.data_split}_{self.args.data_rate}_ep{self.args.il_start}_wight_dic.pkl"), "wb") as fp:
                    pickle.dump(wight_dic, fp)

        for idx in range(test_right.shape[0]):
            _, indices = torch.sort(distance[:, idx], descending=False)
            rank = (indices == idx).nonzero(as_tuple=False).squeeze().item()
            mean_r2l += (rank + 1)
            mrr_r2l += 1.0 / (rank + 1)
            for i in range(len(top_k)):
                if rank < top_k[i]:
                    acc_r2l[i] += 1
        mean_l2r /= test_left.size(0)
        mean_r2l /= test_right.size(0)
        mrr_l2r /= test_left.size(0)
        mrr_r2l /= test_right.size(0)
        for i in range(len(top_k)):
            acc_l2r[i] = round(acc_l2r[i] / test_left.size(0), 4)
            acc_r2l[i] = round(acc_r2l[i] / test_right.size(0), 4)
        gc.collect()
        if not self.args.only_test:
            Loss_out = f", Loss = {self.loss_item:.4f}"
        else:
            Loss_out = ""
            self.epoch = "Test"
            self.early_stop_count = 1

        if self.rank == 0:
            self.logger.info(f"Ep {self.epoch} | l2r: acc of top {top_k} = {acc_l2r}, mr = {mean_l2r:.3f}, mrr = {mrr_l2r:.3f}{Loss_out}")
            self.logger.info(f"Ep {self.epoch} | r2l: acc of top {top_k} = {acc_r2l}, mr = {mean_r2l:.3f}, mrr = {mrr_r2l:.3f}{Loss_out}")
            self.logger.info(
                f"Ep {self.epoch} | Metrics l2r: H@1={acc_l2r[0]:.4f} H@5={acc_l2r[1]:.4f} "
                f"H@10={acc_l2r[2]:.4f} MRR={mrr_l2r:.4f}{Loss_out}"
            )
            self.logger.info(
                f"Ep {self.epoch} | Metrics r2l: H@1={acc_r2l[0]:.4f} H@5={acc_r2l[1]:.4f} "
                f"H@10={acc_r2l[2]:.4f} MRR={mrr_r2l:.4f}{Loss_out}"
            )
            self.early_stop_count -= 1
        if not self.args.only_test and mrr_l2r > max(self.loss_log.acc) and not last_epoch:
            self.logger.info(f"Best model update in Ep {self.epoch}: MRR from [{max(self.loss_log.acc)}] --> [{mrr_l2r}] ... ")
            self.loss_log.update_acc(mrr_l2r)
            self.early_stop_count = self.early_stop_init
            self.best_model_wts = copy.deepcopy(self.model.state_dict())

    def _load_model(self, model, model_name=None):
        if model_name is None:
            model_name = self.args.model_name_save
        save_path = osp.join(self.args.data_path, self.args.model_name, 'save')
        save_path = osp.join(save_path, f'{model_name}.pkl')
        if len(model_name) > 0 and not os.path.exists(save_path):
            print(f"not exists {model_name} !! ")
            pdb.set_trace()
        if (len(model_name) == 0 or not os.path.exists(save_path)) and self.rank == 0:
            if len(model_name) > 0:
                self.logger.info(f"{model_name}.pkl not exist!!")
            else:
                self.logger.info("Random init...")
            model.cuda()
            return model
        if 'Dist' in self.args.model_name:
            model.load_state_dict({k.replace('module.', ''): v for k, v in torch.load(save_path, map_location=self.args.device).items()})
        else:
            state_dict = torch.load(save_path, map_location=self.args.device)

            if isinstance(state_dict, dict) and 'model' in state_dict:
                state_dict = state_dict['model']

            model_dict = model.state_dict()
            new_state_dict = {}

            for k, v in state_dict.items():
                if k in model_dict and model_dict[k].shape == v.shape:
                    new_state_dict[k] = v
                else:
                    if k in model_dict:
                        print(f"skip {k}: {v.shape} -> {model_dict[k].shape}")
                    else:
                        print(f"skip unexpected key: {k}")

            msg = model.load_state_dict(new_state_dict, strict=False)
            print("missing_keys:", msg.missing_keys)
            print("unexpected_keys:", msg.unexpected_keys)
        model.cuda()
        if self.rank == 0:
            self.logger.info(f"loading model [{model_name}.pkl] done!")

        return model

    def _save_model(self, model, input_name=""):

        model_name = self.args.model_name

        save_path = osp.join(self.args.data_path, model_name, 'save')
        os.makedirs(save_path, exist_ok=True)

        if input_name == "":
            input_name = self._save_name_define()
        save_path = osp.join(save_path, f'{input_name}.pkl')

        if model is None:
            return
        if self.args.save_model:
            torch.save(model.state_dict(), save_path)

            self.logger.info(f"saving [{save_path}] done!")

        return save_path


if __name__ == '__main__':
    cfg = cfg()
    cfg.get_args()
    print(cfg)
    cfgs = cfg.update_train_configs()
    set_seed(cfgs.random_seed)
    # -----  Init ----------
    if cfgs.dist and not cfgs.only_test:
        init_distributed_mode(args=cfgs)
    else:
        torch.multiprocessing.set_sharing_strategy('file_system')
    rank = cfgs.rank
    # pprint.pprint(cfgs)

    writer, logger = None, None
    if rank == 0:
        logger = initialize_exp(cfgs)
        logger_path = get_dump_path(cfgs)
        cfgs.time_stamp = "{0:%Y-%m-%dT%H-%M-%S/}".format(datetime.now())
        comment = f'bath_size={cfgs.batch_size} exp_id={cfgs.exp_id}'
        import logging
        log_filename = f"train_{cfgs.time_stamp.strip('/')}.log"
        log_filepath = os.path.join(logger_path, log_filename)
        # 2. 创建文件 handler（追加模式，防止意外覆盖）
        file_handler = logging.FileHandler(log_filepath, mode='a', encoding='utf-8')
        file_handler.setLevel(logging.INFO)

        # 3. 设置格式（与你原有的 logger 格式保持一致）
        formatter = logging.Formatter(
            '[%(asctime)s] %(levelname)s: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)

        # 4. 添加到 logger（检查避免重复添加）
        if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
            logger.addHandler(file_handler)
            logger.info(f"Logger initialized. Logs will be saved to: {log_filepath}")

        comment = f'bath_size={cfgs.batch_size} exp_id={cfgs.exp_id}'
        if not cfgs.no_tensorboard and not cfgs.only_test:
            writer = SummaryWriter(
                log_dir=os.path.join(logger_path, 'tensorboard', cfgs.time_stamp),
                comment=comment
            )

    cfgs.device = torch.device(cfgs.device)

    # print("print c to continue...")
    # -----  Begin ----------
    torch.cuda.set_device(cfgs.gpu)
    runner = Runner(cfgs, writer, logger, rank)
    if cfgs.only_test:
        runner.test(last_epoch=False)
    else:
        runner.run()

    # -----  End ----------
    if not cfgs.no_tensorboard and not cfgs.only_test and rank == 0:
        writer.close()
        logger.info("done!")

    if cfgs.dist and not cfgs.only_test:
        dist.barrier()
        dist.destroy_process_group()
