import random
from dotmap import DotMap
from utils import *
from function import *
from model_module import *
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from vis_utils import ModelVisualizer
import os
np.set_printoptions(suppress=True)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np


class TFBNet(nn.Module):
    def __init__(self, freq_features_dim, in_channels, num_classes=3):
        super().__init__()
        feature_dim = 16
        self.temp_branch = TemporalAttentionBranch(in_channels, out_features=feature_dim)
        self.freq_branch = FrequencyResNetBranch(freq_features_dim, out_features=feature_dim)

        self.fusion_classifier = nn.Sequential(
            nn.Linear(feature_dim * 2, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.65),
            nn.Linear(32, num_classes)
        )

    def forward(self, eeg, freq):

        temp_features = self.temp_branch(eeg)
        freq_features = self.freq_branch(freq)

        combined_features = torch.cat([temp_features, freq_features], dim=1)

        output = self.fusion_classifier(combined_features)

        return output, combined_features

class CustomDatasets(Dataset):
    def __init__(self, seq_data, fre_data, event_data, augment=False):
        self.seq_data = seq_data
        self.fre_data = fre_data
        self.label = event_data
        self.augment = augment

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        seq_data = torch.Tensor(self.seq_data[index])
        fre_data = torch.Tensor(self.fre_data[index])
        label = torch.Tensor(self.label[index])

        mean = torch.mean(seq_data, dim=-1, keepdim=True)
        std = torch.std(seq_data, dim=-1, keepdim=True)
        epsilon = 1e-8
        seq_data = (seq_data - mean) / (std + epsilon)

        if self.augment:
            # 高斯噪声
            if torch.rand(1) > 0.5:
                seq_data = seq_data + torch.randn_like(seq_data) * 0.1

            # 时间掩码
            if torch.rand(1) > 0.5:
                # 随机掩盖5%到15%的时间点
                mask_percentage = 0.05 + torch.rand(1).item() * 0.1
                mask_len = int(seq_data.shape[-1] * mask_percentage)
                mask_start = torch.randint(0, seq_data.shape[-1] - mask_len, (1,)).item()
                seq_data[..., mask_start:mask_start + mask_len] = 0

        return seq_data, fre_data, label

def plot_confusion_matrix(y_true, y_pred, class_names, title='Confusion Matrix'):

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='g', cmap='Blues', xticklabels=class_names, yticklabels=class_names)

    plt.title(title)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def initiate(args, train_loader, valid_loader, test_loader, subject, logger):
    freq_dims = 5 * 16 * 16
    model = TFBNet(freq_dims, args.eeg_channel)

    print(model)
    print(f"The model has {count_parameters(model):,} trainable parameters.")

    model = model.cuda()
    optimizer = optim.AdamW(params=model.parameters(), lr=1e-4, weight_decay=1e-2)# 降低学习率，增加权重衰减

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=1,
                                                                     eta_min=1e-6)  # 调整调度器

    criterion = FocalLoss(gamma=2.0)
    settings = {'model': model,
                'optimizer': optimizer,
                'criterion': criterion,
                'scheduler': scheduler}



    return train_model(settings, args, train_loader, valid_loader, test_loader, subject, logger)


def train_model(settings, args, train_loader, valid_loader, test_loader, subject, logger):
    model = settings['model']
    optimizer = settings['optimizer']
    criterion = settings['criterion']
    scheduler = settings['scheduler']

    def train(model, optimizer, criterion, scheduler):
        model.train()
        proc_loss, proc_size = 0, 0
        num_batches = int(args.n_train // args.batch_size)
        train_acc_sum = 0
        train_loss_sum = 0
        max_grad_norm = 1.0

        for i_batch, batch_data in enumerate(train_loader):
            seq_data, fre_data, train_label = batch_data
            train_label = train_label.squeeze(-1)
            seq_data, fre_data, train_label = seq_data.cuda(), fre_data.cuda(), train_label.cuda()

            batch_size = train_label.size(0)

            preds, _ = model(seq_data, fre_data)
            loss = criterion(preds, train_label.long())

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()

            proc_loss += loss.item() * batch_size
            proc_size += batch_size
            train_loss_sum += loss.item() * batch_size

            predicted = preds.data.max(1)[1]
            train_acc_sum += predicted.eq(train_label).cpu().sum()

            if i_batch % args.log_interval == 0 and i_batch > 0 and i_batch < num_batches:
                avg_loss = proc_loss / proc_size
                avg_acc = train_acc_sum / proc_size
                print('Epoch {:2d} | Batch {:3d}/{:3d} | Train Loss {:5.4f} | Train Acc {:5.4f}'.
                      format(epoch, i_batch, num_batches, avg_loss, avg_acc))
                proc_loss, proc_size, train_acc_sum = 0, 0, 0

        return train_loss_sum / args.n_train

    def evaluate(model, criterion, test=False):
        model.eval()
        if test:
            loader = test_loader
            num_batches = int(args.n_test // args.batch_size)
        else:
            loader = valid_loader
            num_batches = int(args.n_valid // args.batch_size)
        total_loss = 0.0
        proc_size = 0

        all_features = []
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for i_batch, batch_data in enumerate(loader):
                seq_data, fre_data, test_label = batch_data
                test_label = test_label.squeeze(-1)
                seq_data, fre_data, test_label = seq_data.cuda(), fre_data.cuda(), test_label.cuda()

                proc_size += args.batch_size

                preds, features = model(seq_data, fre_data)
                total_loss += criterion(preds, test_label.long()).item() * args.batch_size

                predicted = preds.data.max(1)[1]  # 32

                # 收集当前批次的预测值和真实值
                all_features.append(features.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(test_label.cpu().numpy())

        all_features = np.concatenate(all_features, axis=0)

        avg_loss = total_loss / proc_size

        avg_acc = accuracy_score(all_targets, all_preds)

        macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)

        return avg_loss, avg_acc, macro_f1, all_targets, all_preds, all_features

    best_epoch = 1
    best_valid = float('inf')
    best_valid_acc = 0
    stale = 0

    train_losses = []
    val_losses = []
    val_accs = []

    for epoch in range(1, args.max_epoch + 1):
        train_loss = train(model, optimizer, criterion, scheduler)
        val_loss, val_acc, val_macro_f1, _, _, _ = evaluate(model, criterion, test=False)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(
            'Epoch {:2d} Finsh | Subject {} | Train Loss {:5.4f} | Valid Loss {:5.4f} | Valid Acc {:5.4f} | Valid Macro-F1 {:5.4f}'.format(
                epoch, args.subject_number, train_loss, val_loss, val_acc, val_macro_f1))
        print("-" * 50)

        scheduler.step(val_loss)

        if val_loss < best_valid and val_acc >= best_valid_acc:
            best_valid = val_loss
            best_valid_acc = val_acc
            best_epoch = epoch
            print(f"Saved model at pre_trained_models_new/{save_load_name(args, name=args.name)}.pt!")
            save_model(args, model, name=args.name)
            stale = 0
        else:
            stale += 1
            if stale > args.patience:
                print(f"Early stopping at epoch {epoch}!")
                break
    print("-" * 50)
    print(f"训练结束。最佳验证准确率出现在 Epoch {best_epoch}: {best_valid_acc:.4f}")

    print("正在加载最佳模型以进行最终测试...")
    model = load_model(args, name=args.name)

    test_loss, test_acc, test_macro_f1, test_targets, test_preds, test_features = evaluate(model, criterion, test=True)

    print("-" * 50)
    print("最终测试结果:")
    print(f"  - 损失: {test_loss:.4f}")
    print(f"  - 准确率 (Accuracy): {test_acc:.4f}")
    print(f"  - 宏平均F1分数 (Macro-F1): {test_macro_f1:.4f}")
    print("-" * 50)

    results_filename = f"./results/{args.name}_results.npz"

    os.makedirs('./results', exist_ok=True)

    np.savez(
        results_filename,
        train_losses=np.array(train_losses),
        val_losses=np.array(val_losses),
        test_targets=np.array(test_targets),
        test_preds=np.array(test_preds),
        test_features = test_features
    )
    print(f"结果已保存到: {results_filename}")

    # 返回你需要的最终指标
    return test_loss, test_acc, test_macro_f1, test_targets, test_preds, test_features # 比如返回这三个

def main(run_seed, length, logger, name_prefix="Bual_branch_test", data_document_path="./eegdata/"):

    print(f"\n--- Running with seed: {run_seed}, length: {length}s ---")
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed_all(run_seed)
    random.seed(run_seed)
    args = DotMap()
    args.name = f"{name_prefix}_{length}s_seed{run_seed}"
    args.data_document_path = data_document_path
    args.ConType = ["No"]
    args.fs = 250
    args.window_length = math.ceil(args.fs * length)
    args.overlap = 0.5
    args.batch_size = 32
    args.max_epoch = 100
    args.patience = 10
    args.log_interval = 20
    args.image_size = 16
    args.eeg_channel = 26
    args.trail_number = 3
    args.cell_number = None
    args.test_percent = 0.1
    args.vali_percent = 0.1
    args.label_col = 0
    args.delta_low = 1
    args.delta_high = 3
    args.theta_low = 4
    args.theta_high = 7
    args.alpha_low = 8
    args.alpha_high = 13
    args.beta_low = 14
    args.beta_high = 30
    args.gamma_low = 31
    args.gamma_high = 50
    args.log_path = "./result"
    args.frequency_resolution = args.fs / args.window_length
    args.point0_low = math.ceil(args.delta_low / args.frequency_resolution)
    args.point0_high = math.ceil(args.delta_high / args.frequency_resolution) + 1
    args.point1_low = math.ceil(args.theta_low / args.frequency_resolution)
    args.point1_high = math.ceil(args.theta_high / args.frequency_resolution) + 1
    args.point2_low = math.ceil(args.alpha_low / args.frequency_resolution)
    args.point2_high = math.ceil(args.alpha_high / args.frequency_resolution) + 1
    args.point3_low = math.ceil(args.beta_low / args.frequency_resolution)
    args.point3_high = math.ceil(args.beta_high / args.frequency_resolution) + 1
    args.point4_low = math.ceil(args.gamma_low / args.frequency_resolution)
    args.point4_high = math.ceil(args.gamma_high / args.frequency_resolution) + 1
    args.window_metadata = DotMap(start=0, end=1, target=2, index=3, trail_number=4, subject_number=5)

    logger.info(f"--- Running experiment with length: {length}s, seed: {run_seed} ---")

    eeg_data, event_data = read_prepared_data(args)
    eeg_data = np.array(eeg_data, dtype=object)
    event_data = np.vstack(event_data)
    train_eeg, valid_eeg, test_eeg, train_label, valid_label, test_label  = sliding_window(eeg_data, event_data, args)

    fre_train_data = process_frequency_features(train_eeg,args)
    fre_valid_data = process_frequency_features(valid_eeg,args)
    fre_test_data = process_frequency_features(test_eeg,args)

    fre_train_maps = generate_freq_maps_from_vectors(fre_train_data, args)
    fre_valid_maps = generate_freq_maps_from_vectors(fre_valid_data, args)
    fre_test_maps = generate_freq_maps_from_vectors(fre_test_data, args)

    fre_train_data = fre_train_maps.reshape(fre_train_maps.shape[0], -1)
    fre_valid_data = fre_valid_maps.reshape(fre_valid_maps.shape[0], -1)
    fre_test_data = fre_test_maps.reshape(fre_test_maps.shape[0], -1)

    seq_train_data = np.expand_dims(train_eeg, axis=-1)
    seq_test_data = np.expand_dims(test_eeg, axis=-1)
    seq_valid_data = np.expand_dims(valid_eeg, axis=-1)

    np.random.seed(run_seed)
    np.random.shuffle(fre_train_data)
    np.random.seed(run_seed)
    np.random.shuffle(seq_train_data)
    np.random.seed(run_seed)
    np.random.shuffle(train_label)

    np.random.seed(run_seed)
    np.random.shuffle(fre_test_data)
    np.random.seed(run_seed)
    np.random.shuffle(seq_test_data)
    np.random.seed(run_seed)
    np.random.shuffle(test_label)

    np.random.seed(run_seed)
    np.random.shuffle(fre_valid_data)
    np.random.seed(run_seed)
    np.random.shuffle(seq_valid_data)
    np.random.seed(run_seed)
    np.random.shuffle(valid_label)

    train_label = train_label - 1
    test_label = test_label - 1
    valid_label = valid_label - 1

    print(f"修正后的标签唯一值: {np.unique(train_label)}")

    train_label = train_label.astype(np.int64)
    valid_label = valid_label.astype(np.int64)
    test_label = test_label.astype(np.int64)

    print("训练集标签分布:", np.unique(train_label, return_counts=True))
    print("验证集标签分布:", np.unique(valid_label, return_counts=True))
    print("测试集标签分布:", np.unique(test_label, return_counts=True))

    args.n_train = np.size(train_label)
    args.n_valid = np.size(valid_label)
    args.n_test = np.size(test_label)

    seq_train_data = seq_train_data.transpose(0, 3, 2, 1)
    seq_valid_data = seq_valid_data.transpose(0, 3, 2, 1)
    seq_test_data = seq_test_data.transpose(0, 3, 2, 1)

    print("Label shape:", train_label.shape)
    print("Label values:", train_label)

    train_loader = DataLoader(dataset=CustomDatasets(seq_train_data, fre_train_data, train_label, augment=True),
                                  batch_size=args.batch_size, drop_last=True)
    valid_loader = DataLoader(dataset=CustomDatasets(seq_valid_data, fre_valid_data, valid_label),
                                  batch_size=args.batch_size, drop_last=True)
    test_loader = DataLoader(dataset=CustomDatasets(seq_test_data, fre_test_data, test_label),
                                 batch_size=args.batch_size, drop_last=True)


    test_loss, test_acc, test_macro_f1, test_targets, test_preds, test_features = initiate(args, train_loader,
                                                                                           valid_loader, test_loader,
                                                                                           args.name, logger)

    try:
        print("正在生成可解释性图表")
        best_model = load_model(args, name=args.name)
        best_model.cuda()

        visualizer = ModelVisualizer(best_model, save_dir=f"./vis_results/{length}s")

        vis_loader = DataLoader(dataset=CustomDatasets(seq_test_data, fre_test_data, test_label),
                                batch_size=8, shuffle=True)

        visualizer.run_visualization(vis_loader, args, run_id=run_seed)

    except Exception as e:
        print(f"可视化生成失败: {e}")
        import traceback
        traceback.print_exc()

    # 记录当次 seed 的最终结果到日志
    logger.info(f"Final results for seed {run_seed}: Accuracy={test_acc:.4f}, Macro-F1={test_macro_f1:.4f}, Loss={test_loss:.4f}")
    logger.info("-" * 50)

    # 返回当次实验的最终准确率和F1
    return test_acc, test_macro_f1


if __name__ == "__main__":
    # --- 实验配置 ---
    window_lengths_to_test = [1,2,3,4,5]
    num_independent_runs = 10
    all_results = {}

    print("=" * 60)
    print("STARTING AUTOMATED EXPERIMENT SUITE")
    print(f"Window Lengths to test: {window_lengths_to_test}")
    print(f"Independent runs per length: {num_independent_runs}")
    print("=" * 60)

    for length in window_lengths_to_test:

        # 定义一个只与 length 相关的日志文件名
        log_name = f"Experiment_Length_{length}s_Summary_test"
        # 假设 get_logger 的第三个参数是可选的，或者你也可以调整它
        log_path = "./result"
        logger = get_logger(log_name, log_path, length)

        print(f"\n{'#' * 50}")
        print(f"#####  Testing Window Length: {length} seconds  #####")
        print(f"#####  Logs will be saved to {log_name}.log  #####")
        print(f"{'#' * 50}")

        logger.info(f"{'=' * 30} Starting Experiments for Length: {length}s {'=' * 30}")

        accuracies_for_current_length = []
        f1_scores_for_current_length = []

        for i in range(num_independent_runs):
            seed = i + 1

            final_acc, final_f1 = main(run_seed=seed, length=length, logger=logger)

            accuracies_for_current_length.append(final_acc)
            f1_scores_for_current_length.append(final_f1)

        mean_acc = np.mean(accuracies_for_current_length)
        std_acc = np.std(accuracies_for_current_length)
        mean_f1 = np.mean(f1_scores_for_current_length)
        std_f1 = np.std(f1_scores_for_current_length)

        logger.info(f"--- Summary for Length: {length}s ---")
        logger.info(f"Mean Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
        logger.info(f"Mean Macro-F1: {mean_f1:.4f} ± {std_f1:.4f}")
        logger.info(f"{'=' * 80}\n")

        all_results[length] = {
            'accuracies': accuracies_for_current_length,
            'f1_scores': f1_scores_for_current_length
        }

    print("\n\n" + "=" * 80)
    print("ALL EXPERIMENTS COMPLETED. FINAL RESULTS:")
    print("=" * 80)
    print(f"{'Window Length':<15} | {'Mean Accuracy':<20} | {'Mean Macro-F1':<20} | {'Format (Acc % ± Std)':<25}")
    print("-" * 80)

    for length, results in all_results.items():
        accuracies = results['accuracies']
        f1_scores = results['f1_scores']

        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)

        mean_f1 = np.mean(f1_scores)
        std_f1 = np.std(f1_scores)

        print(
            f"{f'{length}s':<15} | {mean_acc:<20.4f} | {mean_f1:<20.4f} | {f'{mean_acc * 100:.2f} ± {std_acc * 100:.2f}':<25}")

    print("=" * 80)


