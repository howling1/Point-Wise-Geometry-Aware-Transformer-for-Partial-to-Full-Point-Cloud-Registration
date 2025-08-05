from typing import Dict

import torch
import ipdb
from tqdm import tqdm
import numpy as np
from sklearn.metrics import r2_score

from geotransformer.engine.base_tester import BaseTester
from geotransformer.utils.summary_board import SummaryBoard
from geotransformer.utils.timer import Timer
from geotransformer.utils.common import get_log_string
from geotransformer.utils.torch import release_cuda, to_cuda
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


class SingleTester(BaseTester):
    def __init__(self, cfg, parser=None, cudnn_deterministic=True):
        super().__init__(cfg, parser=parser, cudnn_deterministic=cudnn_deterministic)

    def before_test_epoch(self):
        pass

    def before_test_step(self, iteration, data_dict):
        pass

    def test_step(self, iteration, data_dict) -> Dict:
        pass

    def eval_step(self, iteration, data_dict, output_dict) -> Dict:
        pass

    def after_test_step(self, iteration, data_dict, output_dict, result_dict):
        pass

    def after_test_epoch(self):
        pass

    def summary_string(self, iteration, data_dict, output_dict, result_dict):
        return get_log_string(result_dict)

    def run(self):
        assert self.test_loader is not None
        self.load_snapshot(self.args.snapshot)
        self.model.eval()
        torch.set_grad_enabled(False)
        self.before_test_epoch()
        summary_board = SummaryBoard(adaptive=True)
        timer = Timer()
        total_iterations = len(self.test_loader)
        pbar = tqdm(enumerate(self.test_loader), total=total_iterations)

        r2_r = []
        r2_t = []
        rmse_list = []

        worst_rmse = 0.
        worst_pcd_path = ''

        src_cartilage_feats = []
        ref_cartilage_feats = []
        src_pelvis_feats = []
        ref_pelvis_feats = []
        src_femur_feats = []
        ref_femur_feats = []
        src_tibia_feats = []
        ref_tibia_feats = []


        for iteration, data_dict in pbar:
            # if data_dict['overlap'] > 0.48:
            #     continue


            # on start
            self.iteration = iteration + 1
            data_dict = to_cuda(data_dict)
            self.before_test_step(self.iteration, data_dict)
            # test step
            torch.cuda.synchronize()
            timer.add_prepare_time()
            output_dict = self.test_step(self.iteration, data_dict)
            torch.cuda.synchronize()
            timer.add_process_time()
            # eval step
            result_dict = self.eval_step(self.iteration, data_dict, output_dict)

            rmse_list.append(result_dict['RMSE'].cpu().item())

            rmse = result_dict['RMSE']
            if rmse > worst_rmse:
                worst_rmse = rmse
                worst_pcd_path = data_dict['file_path']

            if 'rotations' in result_dict:
                r2_r.append(result_dict.pop('rotations'))
            if 'translations' in result_dict:
                r2_t.append(result_dict.pop('translations'))
            # after step
            self.after_test_step(self.iteration, data_dict, output_dict, result_dict)
            # logging
            result_dict = release_cuda(result_dict)
            summary_board.update_from_result_dict(result_dict)
            message = self.summary_string(self.iteration, data_dict, output_dict, result_dict)
            message += f', {timer.tostring()}'
            pbar.set_description(message)
            torch.cuda.empty_cache()

            # # # t-sne preparation
            # src_feats = output_dict['src_feats_c_pooled']
            # ref_feats = output_dict['ref_feats_c_pooled']

            # if data_dict['condition'] == 'cartilage':
            #     src_cartilage_feats.append(src_feats)
            #     ref_cartilage_feats.append(ref_feats)
            # elif data_dict['condition'] == 'pelvis':
            #     src_pelvis_feats.append(src_feats)
            #     ref_pelvis_feats.append(ref_feats)
            # elif data_dict['condition'] == 'femur':
            #     src_femur_feats.append(src_feats)
            #     ref_femur_feats.append(ref_feats)
            # elif data_dict['condition'] == 'tibia':
            #     src_tibia_feats.append(src_feats)
            #     ref_tibia_feats.append(ref_feats)


        self.after_test_epoch()

        summary_dict = summary_board.summary()

        if len(r2_r) != 0:
            gt_rotations = np.stack([record[0] for record in r2_r], axis=0)
            pre_rotations = np.stack([record[1] for record in r2_r], axis=0)
            summary_dict['r2_rotation'] = r2_score(gt_rotations, pre_rotations)

        if len(r2_t) != 0:
            gt_translations = np.stack([record[0] for record in r2_t], axis=0)
            pre_translations = np.stack([record[1] for record in r2_t], axis=0)
            summary_dict['r2_translation'] = r2_score(gt_translations, pre_translations)

        message = get_log_string(result_dict=summary_dict, timer=timer)
        self.logger.critical(message)

        # caculate rmse avg for less than 20mm
        filtered = [x for x in rmse_list if x < 10]
        avg_rmse = sum(filtered) / len(filtered)
        print('rmse less than 20mm:', avg_rmse)

        # # visualize rmse distribution
        # plt.figure(figsize=(8, 5))
        # ax = sns.histplot(rmse_list, kde=True, bins=100, color='skyblue', edgecolor='black')

        # # 添加柱子数值标签
        # for patch in ax.patches:
        #     height = patch.get_height()
        #     if height > 0:
        #         ax.annotate(f'{int(height)}',  # 或用 f'{height:.1f}' 保留小数
        #                     xy=(patch.get_x() + patch.get_width() / 2, height),
        #                     xytext=(0, 3),
        #                     textcoords='offset points',
        #                     ha='center', va='bottom', fontsize=9)

        # plt.title("RMSE Distribution")
        # plt.xlabel("RMSE")
        # plt.ylabel("Frequency")
        # plt.show()

        # # 排序数据
        # sorted_data = sorted(rmse_list)

        # # X 轴为索引，Y 为数值
        # plt.bar(range(len(sorted_data)), sorted_data, color='skyblue', edgecolor='black')
        # plt.ylabel("RMSE")
        # plt.tight_layout()
        # plt.show()

        print('worst path:', worst_pcd_path)
        print('worst rmse:', worst_rmse)

        # src_cartilage_feats = torch.stack(src_cartilage_feats).cpu().numpy()
        # ref_cartilage_feats = torch.stack(ref_cartilage_feats).cpu().numpy()
        # src_pelvis_feats = torch.stack(src_pelvis_feats).cpu().numpy()
        # ref_pelvis_feats = torch.stack(ref_pelvis_feats).cpu().numpy()
        # src_femur_feats = torch.stack(src_femur_feats).cpu().numpy()
        # ref_femur_feats = torch.stack(ref_femur_feats).cpu().numpy()
        # src_tibia_feats = torch.stack(src_tibia_feats).cpu().numpy()
        # ref_tibia_feats = torch.stack(ref_tibia_feats).cpu().numpy()

        # all_feats = np.concatenate([
        #     src_cartilage_feats,
        #     # ref_cartilage_feats,
        #     src_pelvis_feats,
        #     # ref_pelvis_feats,
        #     src_femur_feats,
        #     # ref_femur_feats,
        #     src_tibia_feats,
        #     # ref_tibia_feats
        # ], axis=0)


        # labels = np.concatenate([
        #     np.full(len(src_cartilage_feats), 0),
        #     # np.full(len(ref_cartilage_feats), 1),
        #     np.full(len(src_pelvis_feats), 2),
        #     # np.full(len(ref_pelvis_feats), 3),
        #     np.full(len(src_femur_feats), 4),
        #     # np.full(len(ref_femur_feats), 5),
        #     np.full(len(src_tibia_feats), 6),
        #     # np.full(len(ref_tibia_feats), 7)
        # ])
                

        # tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, random_state=42)
        # features_2d = tsne.fit_transform(all_feats)

        # score = silhouette_score(features_2d, labels)
        


        # # 准备 DataFrame 用于 seaborn
        # df = pd.DataFrame({
        #     'x': features_2d[:, 0],
        #     'y': features_2d[:, 1],
        #     'label': labels
        # })

        # # 映射整数标签到字符串
        # label_names = {
        #     0: 'T-cart',
        #     2: 'pelvis',
        #     4: 'femur',
        #     6: 'tibia'
        # }
        # df['label_name'] = df['label'].map(label_names)

        # # 使用 seaborn 绘图
        # plt.figure(figsize=(6, 5))
        # sns.scatterplot(
        #     data=df, x='x', y='y', hue='label_name',
        #     palette='tab10', s=25, alpha=0.7, edgecolor=None, legend=False
        # )
        # # plt.legend(title='Region', fontsize=10, title_fontsize=11)
        # plt.tick_params(labelsize=13)
        # plt.tight_layout()
        # plt.show()

        # print("silhouette-score:", score)