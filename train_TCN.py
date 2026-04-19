import os
import glob
import re
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

# ==========================================
# 1. 超参数与路径配置
# ==========================================
CLEANED_DATA_DIR = "./cleaned_data"
TEST_DATA_DIR = "./wind_test"      # 你的三组 Zero-shot 测试集
MODEL_SAVE_DIR = "./saved_models"

SEQ_LENGTH = 100       # 时间窗口长度 (假设50Hz，即看过去 1 秒的数据)
BATCH_SIZE = 512      # 批次大小
EPOCHS = 30           # 训练轮次
LEARNING_RATE = 1e-3  # 初始学习率

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 使用计算设备: {DEVICE}")

# 特征列名 (必须与清洗脚本严格一致)
FEATURES = ['quat_w', 'quat_x', 'quat_y', 'quat_z', 'vel_x', 'vel_y', 'vel_z',
            'gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z',
            'motor_1', 'motor_2', 'motor_3', 'motor_4', 'ekf2_e', 'ekf2_n']
TARGETS = ['residual_x', 'residual_y', 'residual_z']

# ==========================================
# 2. 数据集构建 (滑动窗口 Sliding Window)
# ==========================================
class WindSequenceDataset(Dataset):
    def __init__(self, data_dir, seq_length):
        self.seq_length = seq_length
        self.X, self.Y = [], []
        
        csv_files = glob.glob(os.path.join(data_dir, "*_cleaned.csv"))
        print(f"📂 正在加载 {len(csv_files)} 个训练文件...")
        
        feature_cols = [f"{c}_scaled" for c in FEATURES]
        target_cols = [f"{c}_scaled" for c in TARGETS]
        
        for f in csv_files:
            df = pd.read_csv(f)
            x_data = df[feature_cols].values
            y_data = df[target_cols].values
            
            # 构建滑动窗口 (步长为1，提取极其丰富的样本)
            for i in range(len(df) - seq_length):
                self.X.append(x_data[i : i + seq_length])
                # 预测目标是窗口最后时刻的真实残差
                self.Y.append(y_data[i + seq_length - 1]) 
                
        self.X = np.array(self.X, dtype=np.float32)
        self.Y = np.array(self.Y, dtype=np.float32)
        # PyTorch Conv1d 要求输入格式为 (Batch, Channels, Seq_Length)
        self.X = np.transpose(self.X, (0, 2, 1))
        
        print(f"✅ 数据集加载完成！样本总数: {len(self.X)}, 形状: {self.X.shape}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.Y[idx])

# ==========================================
# 3. TCN 核心网络结构搭建
# ==========================================
class Chomp1d(nn.Module):
    """裁剪模块：保证因果卷积，使得输出长度与输入对齐，绝不泄漏未来数据"""
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        # 匹配残差连接的维度
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TCNHybridModel(nn.Module):
    def __init__(self, input_size=19, output_size=3, num_channels=[32, 64, 128, 128, 128], kernel_size=3, dropout=0.2):
        super(TCNHybridModel, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i  # 膨胀率: 1, 2, 4...
            in_channels = input_size if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)]
        self.tcn = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], output_size)

    def forward(self, x):
        y1 = self.tcn(x)            # 输出形状: (Batch, Channels, Seq_Len)
        out = self.linear(y1[:, :, -1]) # 取序列最后一个时间步的特征进行预测
        return out

# ==========================================
# 4. Zero-Shot 原始测试集预处理与验证
# ==========================================
def evaluate_zero_shot_files(model, device):
    print("\n" + "="*50)
    print("🚀 开始 Zero-Shot 多维混合风测试")
    print("="*50)
    
    feature_scaler = joblib.load(os.path.join(MODEL_SAVE_DIR, "feature_scaler.pkl"))
    target_scaler = joblib.load(os.path.join(MODEL_SAVE_DIR, "target_scaler.pkl"))
    
    test_files = glob.glob(os.path.join(TEST_DATA_DIR, "*.csv"))
    if not test_files:
        print("⚠️ 未在 ./wind_test 目录下找到测试集 CSV！")
        return

    model.eval()
    for f in test_files:
        df = pd.read_csv(f)
        df.fillna(method='ffill', inplace=True)
        df.fillna(method='bfill', inplace=True)
        
        # 提取真值与 EKF2 基准 (用于最后还原与对比)
        truth_x = df['truth_x'].values
        truth_y = df['truth_y'].values
        ekf2_e = df['ekf2_e'].values
        ekf2_n = df['ekf2_n'].values
        
        # 提取并归一化输入特征
        x_raw = df[FEATURES].values
        x_scaled = feature_scaler.transform(x_raw)
        
        # 构建测试滑动窗口
        X_test = []
        for i in range(len(x_scaled) - SEQ_LENGTH):
            X_test.append(x_scaled[i : i + SEQ_LENGTH])
            
        X_test = np.array(X_test, dtype=np.float32)
        X_test = np.transpose(X_test, (0, 2, 1))
        X_tensor = torch.tensor(X_test).to(device)
        
        # 模型推理预测残差
        with torch.no_grad():
            pred_residual_scaled = model(X_tensor).cpu().numpy()
            
        # 反归一化得到真实的残差值 (m/s)
        pred_residual = target_scaler.inverse_transform(pred_residual_scaled)
        
        # 【混合模型核心】：最终预测风速 = EKF2估计值 + TCN预测的残差
        # 注意：由于滑动窗口损失了前 SEQ_LENGTH 个点，需要对齐索引
        final_pred_x = ekf2_e[SEQ_LENGTH:] + pred_residual[:, 0]
        final_pred_y = ekf2_n[SEQ_LENGTH:] + pred_residual[:, 1]
        
        true_x_aligned = truth_x[SEQ_LENGTH:]
        true_y_aligned = truth_y[SEQ_LENGTH:]
        
        # 计算 RMSE
        rmse_x = np.sqrt(np.mean((final_pred_x - true_x_aligned)**2))
        rmse_y = np.sqrt(np.mean((final_pred_y - true_y_aligned)**2))
        
        print(f"📊 测试集: {os.path.basename(f)}")
        print(f"   ➤ X向 (East) RMSE 误差: {rmse_x:.3f} m/s")
        print(f"   ➤ Y向 (North) RMSE 误差: {rmse_y:.3f} m/s")

# ==========================================
# 5. 主训练流程
# ==========================================
def main():
    # 1. 准备数据
    dataset = WindSequenceDataset(CLEANED_DATA_DIR, SEQ_LENGTH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    
    # 2. 初始化模型
    model = TCNHybridModel(input_size=19, output_size=3).to(DEVICE)
    criterion = nn.SmoothL1Loss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
    
    # 3. 开始训练
    print("\n" + "="*50)
    print("🏃 开始训练 TCN 混合模型...")
    print("="*50)
    
    history_loss = []
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * batch_x.size(0)
            
        epoch_loss /= len(dataset)
        history_loss.append(epoch_loss)
        scheduler.step(epoch_loss)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss (MSE): {epoch_loss:.6f} | LR: {current_lr:.6f}")
        
    # 保存模型
    torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, "tcn_hybrid_model.pth"))
    print("\n💾 TCN 模型权重已保存至 ./saved_models/tcn_hybrid_model.pth")
    
    # 4. 绘制训练损失曲线
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, EPOCHS+1), history_loss, marker='o', linestyle='-', color='b', label='Training Loss (MSE)')
    plt.title("TCN Hybrid Model Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    plt.savefig("tcn_training_loss.png")
    print("📈 训练 Loss 曲线已保存为 tcn_training_loss.png")
    
    # 5. 执行 Zero-Shot 测试集验证
    evaluate_zero_shot_files(model, DEVICE)

if __name__ == "__main__":
    main()