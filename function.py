import math
import pandas as pd
import torch
from importlib import reload
from scipy.io import loadmat
from utils import makePath, cart2sph, pol2cart
import numpy as np

def get_logger(name, log_path, length):
    import logging
    reload(logging)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    logfile = makePath(log_path) + "/Train"+str(length)+"s_" + name + ".log"
    fh = logging.FileHandler(logfile, mode='w')
    fh.setLevel(logging.DEBUG)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")
    fh.setFormatter(formatter)

    logger.addHandler(fh)

    if log_path == "./result/test":
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    return logger


def azim_proj(pos):
    """
    Computes the Azimuthal Equidistant Projection of input point in 3D Cartesian Coordinates.
    Imagine a plane being placed against (tangent to) a globe. If
    a light source inside the globe projects the graticule onto
    the plane the result would be a planar, or azimuthal, map
    projection.

    :param pos: position in 3D Cartesian coordinates
    :return: projected coordinates using Azimuthal Equidistant Projection
    """
    [r, elev, az] = cart2sph(pos[0], pos[1], pos[2])
    return pol2cart(az, math.pi / 2 - elev)





def gen_images(data, args):

    # ========== 1. 电极位置预处理 ==========
    locs = loadmat('./standard_1020_26ch.mat')
    locs_3d = locs['data']
    locs_2d = np.array([azim_proj(e) for e in locs_3d])

    # 提前计算归一化参数
    x_min, x_max = locs_2d[:, 0].min(), locs_2d[:, 0].max()
    y_min, y_max = locs_2d[:, 1].min(), locs_2d[:, 1].max()

    # ========== 2. 数据质量检查 ==========
    # 检查并处理无效数据
    data = np.nan_to_num(data, nan=0.0)
    channel_std = np.std(data, axis=0)
    if np.any(channel_std < 1e-6):
        print(f"警告: {sum(channel_std < 1e-6)}个通道标准差接近0")
        data[:, channel_std < 1e-6] = np.random.normal(0, 1e-6,
                                                       size=(data.shape[0], sum(channel_std < 1e-6)))

    # ========== 3. GPU设备设置 ==========
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # ========== 4. 数据标准化 (GPU上执行) ==========
    data_tensor = torch.FloatTensor(data).to(device)
    # 使用更稳定的标准化方法
    data_mean = data_tensor.mean(dim=1, keepdim=True)
    data_std = data_tensor.std(dim=1, keepdim=True)
    min_std = torch.min(data_std).item()
    print(f"诊断信息：当前批次数据标准差的最小值为: {min_std:.2e}")  # 使用科学计数法打印
    if min_std < 1e-6 and min_std > 0:
        print(f"警告：检测到标准差 {min_std:.2e} 小于阈值1e-6，将被替换为1.0。")

    data_std[data_std < 1e-6] = 1.0  # 防止除0
    data_tensor = (data_tensor - data_mean) / data_std

    # ========== 5. 网格生成优化 ==========
    grid_x, grid_y = np.mgrid[
                     x_min:x_max:args.image_size * 1j,
                     y_min:y_max:args.image_size * 1j]

    # 向量化归一化计算
    grid_norm = np.stack([
        (grid_x - x_min) / (x_max - x_min) * 2 - 1,
        (grid_y - y_min) / (y_max - y_min) * 2 - 1
    ], axis=-1)

    grid = torch.FloatTensor(grid_norm).to(device)
    grid = grid.unsqueeze(0).expand(data.shape[0], -1, -1, -1)

    # ========== 6. 批处理插值优化 ==========
    # 使用内存更高效的虚拟图像构造
    dummy_img = torch.zeros((data.shape[0], 1, locs_2d.shape[0], 1),
                            device=device)
    dummy_img[:, 0, :, 0] = data_tensor

    # 使用CUDA流和固定内存
    with torch.cuda.stream(torch.cuda.Stream()):
        images = torch.nn.functional.grid_sample(
            dummy_img,
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True
        ).squeeze(1)

    # ========== 7. 后处理 ==========
    images_np = images.cpu().numpy()
    images_np = np.nan_to_num(images_np)

    # 内存清理
    del data_tensor, grid, dummy_img
    torch.cuda.empty_cache()

    return images_np


def generate_freq_maps_from_vectors(freq_vectors, args):
    """
    一个包装函数，调用你的gen_images来为每个频带生成图像。

    参数:
    - freq_vectors (np.ndarray): 形状为 (n_samples, n_channels * n_bands) 的频域特征。
    - args: 配置对象，包含 image_size。

    返回:
    - np.ndarray: 形状为 (n_samples, n_bands, image_size, image_size) 的图像数据。
    """
    n_samples = freq_vectors.shape[0]
    n_channels = args.eeg_channel
    n_bands = freq_vectors.shape[1] // n_channels

    # 将 (n_samples, 130) -> (n_samples, 26, 5)
    freq_matrix = freq_vectors.reshape(n_samples, n_channels, n_bands)

    all_band_images = []
    # 遍历每一个频带
    for i in range(n_bands):
        # 取出所有样本的第 i 个频带的特征
        # data_for_one_band shape: (n_samples, n_channels)
        data_for_one_band = freq_matrix[:, :, i]

        # 调用现有的 gen_images 函数
        # 它会返回 (n_samples, image_size, image_size) 的图像
        images_one_band = gen_images(data_for_one_band, args)

        # 增加一个通道维度 (n_samples, 1, image_size, image_size)
        all_band_images.append(np.expand_dims(images_one_band, axis=1))

    # 将5个频带的图像沿着通道维度拼接起来
    final_images = np.concatenate(all_band_images, axis=1)

    return final_images


def read_prepared_data(args):
    data = []
    target = []

    for l in range(len(args.ConType)):


        label = pd.read_csv(args.data_document_path + "label" + ".csv", header=None)
        for k in range(args.trail_number):
            filename = args.data_document_path + "s" + str(k + 1) + "_processed.csv"
            data_pf = pd.read_csv(filename, header=None)
            eeg_data = data_pf.iloc[:, :]

            data.append(eeg_data.to_numpy())
            target.append(label.iloc[k, args.label_col])

    return data, target


def sliding_window(eeg_datas, labels, args):

    window_size = args.window_length
    stride = int(window_size * (1 - args.overlap))

    all_train_eeg = []
    all_valid_eeg = []
    all_test_eeg = []
    all_train_labels = []
    all_valid_labels = []
    all_test_labels = []

    # 遍历每一个被试/试验 (e.g., eeg_datas 的每一个元素)
    for m in range(len(labels)):
        eeg_subject = eeg_datas[m]
        label_subject = labels[m]

        subject_windows = []
        subject_new_labels = []

        # 1. 对当前这一个被试的数据进行滑动窗口
        for i in range(0, eeg_subject.shape[0] - window_size + 1, stride):
            window = eeg_subject[i:i + window_size, :]
            subject_windows.append(window)
            subject_new_labels.append(label_subject)

        subject_windows = np.array(subject_windows, dtype=np.float32)
        subject_new_labels = np.array(subject_new_labels)

        # 2. 定义当前被试数据的分割点
        num_windows_subject = len(subject_windows)
        train_split_point = int(num_windows_subject * 0.8)
        valid_split_point = int(num_windows_subject * 0.9)

        # 3. 对当前这一个被试的窗口进行切片，划分出训练、验证、测试三部分
        train_part_eeg = subject_windows[ : train_split_point]
        valid_part_eeg = subject_windows[train_split_point : valid_split_point]
        test_part_eeg = subject_windows[valid_split_point : ]

        train_part_labels = subject_new_labels[:train_split_point]
        valid_part_labels = subject_new_labels[train_split_point : valid_split_point]
        test_part_labels = subject_new_labels[valid_split_point : ]

        # 4. 将切分好的数据块加入总列表
        all_train_eeg.append(train_part_eeg)
        all_valid_eeg.append(valid_part_eeg)
        all_test_eeg.append(test_part_eeg)
        all_train_labels.append(train_part_labels)
        all_valid_labels.append(valid_part_labels)
        all_test_labels.append(test_part_labels)

    # 5. 使用 concatenate 将所有被试的对应部分拼接成最终的数据集
    final_train_eeg = np.concatenate(all_train_eeg, axis=0)
    final_valid_eeg = np.concatenate(all_valid_eeg, axis=0)
    final_test_eeg = np.concatenate(all_test_eeg, axis=0)
    final_train_labels = np.concatenate(all_train_labels, axis=0).reshape(-1, 1)
    final_valid_labels = np.concatenate(all_valid_labels, axis=0).reshape(-1, 1)
    final_test_labels = np.concatenate(all_test_labels, axis=0).reshape(-1, 1)

    # 打印最终的数据形状，方便调试
    print("--- 数据集划分完毕 (按被试内划分) ---")
    print(f"训练集形状: {final_train_eeg.shape}, 训练标签形状: {final_train_labels.shape}")
    print(f"验证集形状: {final_valid_eeg.shape}, 验证标签形状: {final_valid_labels.shape}")
    print(f"测试集形状: {final_test_eeg.shape}, 测试标签形状: {final_test_labels.shape}")
    print("------------------------------------------")

    return final_train_eeg, final_valid_eeg, final_test_eeg, final_train_labels, final_valid_labels, final_test_labels


def calculate_band_power(window, args, low_point, high_point):

    # 1. 执行傅里叶变换
    fft_data = np.fft.fft(window, n=args.window_length, axis=0)

    # 2. 计算功率谱
    power_data = np.abs(fft_data) ** 2

    # 3. 对指定频带的功率求和
    band_power = np.sum(power_data[low_point:high_point, :], axis=0)

    return band_power


def to_alpha0(data, args):
    alpha_data = [calculate_band_power(window, args, args.point0_low, args.point0_high) for window in data]
    return np.stack(alpha_data, axis=0)

def to_alpha1(data, args):
    alpha_data = [calculate_band_power(window, args, args.point1_low, args.point1_high) for window in data]
    return np.stack(alpha_data, axis=0)

def to_alpha2(data, args):
    alpha_data = [calculate_band_power(window, args, args.point2_low, args.point2_high) for window in data]
    return np.stack(alpha_data, axis=0)

def to_alpha3(data, args):
    alpha_data = [calculate_band_power(window, args, args.point3_low, args.point3_high) for window in data]
    return np.stack(alpha_data, axis=0)

def to_alpha4(data, args):
    alpha_data = [calculate_band_power(window, args, args.point4_low, args.point4_high) for window in data]
    return np.stack(alpha_data, axis=0)


def process_frequency_features(eeg_windows, args):
    """
    为一批EEG窗口计算高质量的频域特征。
    1. 计算5个频带的绝对功率。
    2. 转换为相对功率。
    3. 对每个窗口的相对功率进行通道归一化。

    参数:
    - eeg_windows (np.ndarray): 滑动窗口后的EEG数据，
                               形状 (n_samples, window_length, n_channels)。
    - args: 包含频带定义等参数的配置对象。

    返回:
    - processed_features (np.ndarray): 处理后的频域特征，
                                       形状 (n_samples, n_channels * 5)。
    """
    n_samples = eeg_windows.shape[0]
    n_channels = eeg_windows.shape[2]
    epsilon = 1e-9

    # 定义频带范围
    band_points = [
        (args.point0_low, args.point0_high),  # Delta
        (args.point1_low, args.point1_high),  # Theta
        (args.point2_low, args.point2_high),  # Alpha
        (args.point3_low, args.point3_high),  # Beta
        (args.point4_low, args.point4_high)  # Gamma
    ]

    all_processed_features = []

    print(f"正在处理 {n_samples} 个窗口的频域特征...")

    # 遍历每一个EEG窗口
    for i in range(n_samples):
        window = eeg_windows[i]  # shape: (window_length, n_channels)

        # --- 1. 计算每个频带的绝对功率 ---
        # absolute_powers shape: (5, n_channels)
        absolute_powers = np.array([
            calculate_band_power(window, args, low, high) for low, high in band_points
        ])

        # --- 2. 转换为相对功率 ---
        # total_power shape: (n_channels, )
        total_power = np.sum(absolute_powers, axis=0)

        # relative_powers shape: (5, n_channels)
        relative_powers = absolute_powers / (total_power + epsilon)

        # --- 3. 对每个频带内的通道进行Z-Score归一化 ---
        # mean shape: (5, 1), std shape: (5, 1)
        mean_per_band = np.mean(relative_powers, axis=1, keepdims=True)
        std_per_band = np.std(relative_powers, axis=1, keepdims=True)

        normalized_powers = (relative_powers - mean_per_band) / (std_per_band + epsilon)

        flat_features = normalized_powers.T.flatten()

        all_processed_features.append(flat_features)

    print("频域特征处理完成！")
    return np.array(all_processed_features)