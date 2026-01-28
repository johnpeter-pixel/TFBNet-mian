import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os


class ModelVisualizer:
    def __init__(self, model, save_dir="./vis_results"):
        self.model = model
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # --- 1. 准备 Grad-CAM ---
        # 针对 FrequencyResNetBranch 的结构定位最后一层卷积
        # 结构是: resnet_backbone -> [Conv, BN, ReLU, ResBlock, ResBlock(这里), Pool]
        # ResBlock 内部是: conv1 -> ... -> conv2 (最后一层)
        self.target_layer = model.freq_branch.resnet_backbone[4].conv2

        self.gradients = None
        self.activations = None

        # 注册钩子用于 Grad-CAM
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def compute_grad_cam(self, class_idx):
        """计算频率分支的 Grad-CAM"""
        gradients = self.gradients.cpu().data.numpy()[0]  # [Channels, H, W]
        activations = self.activations.cpu().data.numpy()[0]  # [Channels, H, W]

        # 全局平均池化梯度得到权重
        weights = np.mean(gradients, axis=(1, 2))

        # 加权求和
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # ReLU & Normalize
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (16, 16))  # 你的 feature map 大小如果是 16x16
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-8)
        return cam

    def compute_temporal_saliency(self, seq_input, freq_input, class_idx):
        """
        计算时间分支的显著性 (Saliency Map)。
        虽然我们可以读 Attention 权重，但在你的模型中，Transformer 后接了 Conv1d 和 Pooling，
        直接看 Input Gradient (梯度) 最能反映“哪个时间点的突变导致了分类结果”。
        """
        self.model.zero_grad()
        if seq_input.grad is not None:
            seq_input.grad.data.zero_()

        seq_input.requires_grad_()

        output, _ = self.model(seq_input, freq_input)
        score = output[0, class_idx]
        score.backward()

        # 获取输入梯度 [1, Channels, Time] -> 取绝对值 -> 平均通道 -> [Time]
        grads = seq_input.grad.data.abs()[0].cpu().numpy()
        saliency = np.mean(grads, axis=0)  # 聚合所有通道

        # 归一化
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
        return saliency

    def get_transformer_weights(self):
        """
        直接读取模型中保存的 Attention Weights。
        代码中 TransformerEncoderLayer 也就是 layers[i] 只有在 forward 后才会有 self.attn_weights
        """
        # 获取最后一层 Encoder 的注意力权重
        # 你的模型有 n_layers=2，我们看最后一层 layers[-1]
        # 权重形状: [Batch, Num_Heads, Seq_Len, Seq_Len]
        attn_weights = self.model.temp_branch.transformer_encoder.layers[-1].attn_weights
        return attn_weights.cpu().detach().numpy()

    def run_visualization(self, loader, args, run_id):
        self.model.eval()

        # 获取一个 Batch
        seq_data, fre_data, labels = next(iter(loader))
        seq_data, fre_data = seq_data.cuda(), fre_data.cuda()

        # 找几个具有代表性的样本 (Low/Med/High)
        classes_map = {0: "Low", 1: "Medium", 2: "High"}

        # 前向传播一次以填充数据
        preds, _ = self.model(seq_data, fre_data)
        pred_labels = torch.argmax(preds, dim=1)

        # 遍历前 N 个样本
        for i in range(min(5, len(labels))):
            true_lbl = int(labels[i].item())
            pred_lbl = int(pred_labels[i].item())

            # 为了演示，我们只画预测正确的
            if true_lbl != pred_lbl: continue

            # 1. 准备单样本输入
            input_seq = seq_data[i:i + 1]  # [1, C, T]
            input_freq = fre_data[i:i + 1]  # [1, Dim]

            # 2. 计算 Saliency (时间突发关注点)
            saliency = self.compute_temporal_saliency(input_seq, input_freq, pred_lbl)

            # 3. 计算 Grad-CAM (空间/频率关注点)
            # 需要重新 forward 一次触发 hook (因为计算 saliency 时可能清空了图)
            self.model.zero_grad()
            out, _ = self.model(input_seq, input_freq)
            out[0, pred_lbl].backward()  # 反向传播触发 hook
            cam = self.compute_grad_cam(pred_lbl)

            # 4. 获取 Attention Matrix (自注意力关系)
            # 这显示了时间点之间的关联强度
            attn_matrix = self.get_transformer_weights()[0]  # [Heads, T, T]
            avg_attn = np.mean(attn_matrix, axis=0)  # 平均多头 [T, T]

            # --- 开始绘图 ---
            fig = plt.figure(figsize=(18, 10))
            plt.suptitle(f"Sample {i} | True: {classes_map[true_lbl]} | Pred: {classes_map[pred_lbl]}", fontsize=16)

            # A. 时间域可视化 (EEG + Saliency)
            ax1 = plt.subplot(2, 2, 1)
            time_axis = np.arange(len(saliency)) / args.fs
            # 画平均EEG波形
            avg_wave = input_seq[0].detach().cpu().numpy().mean(axis=0)
            ax1.plot(time_axis, avg_wave, 'k', alpha=0.5, label='Avg EEG')
            # 画显著性
            ax1_twin = ax1.twinx()
            ax1_twin.plot(time_axis, saliency, 'r', linewidth=2, alpha=0.8, label='Model Focus (Gradient)')
            ax1_twin.fill_between(time_axis, 0, saliency, color='red', alpha=0.2)
            ax1.set_title("Temporal Focus (Where the model looks for features)")
            ax1.set_xlabel("Time (s)")

            # B. Transformer Self-Attention Map
            ax2 = plt.subplot(2, 2, 2)
            # 下采样一下以便显示，否则太密集看不清
            img = ax2.imshow(avg_attn, cmap='viridis', aspect='auto')
            plt.colorbar(img, ax=ax2)
            ax2.set_title("Self-Attention Matrix (Time vs Time dependencies)")
            ax2.set_xlabel("Key Position (Time)")
            ax2.set_ylabel("Query Position (Time)")

            # C. 频域/空间 Grad-CAM
            # 重建输入图像以便显示
            # ResNet 分支把 vector reshape 成了 [1, 5, 16, 16]
            freq_bands = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']
            input_img = input_freq.view(1, 5, 16, 16).detach().cpu().numpy()[0]

            # 画5个频段的输入 + CAM覆盖
            for b in range(5):
                ax = plt.subplot(2, 5, 6 + b)
                # 显示原始 Topomap
                ax.imshow(input_img[b], cmap='jet', origin='lower')
                # 叠加 CAM (作为轮廓或透明层)
                ax.imshow(cam, cmap='gray', alpha=0.4, origin='lower')
                ax.set_title(f"{freq_bands[b]}\n+ Focus")
                ax.axis('off')

            plt.tight_layout()
            plt.savefig(f"{self.save_dir}/{args.name}_vis_{run_id}_sample{i}.png")
            plt.close()

        print(f"Visualization saved to {self.save_dir}")