import os
import glob
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib

# ==========================================
# 1. 路径与参数配置
# ==========================================
TEST_DATA_DIR = "./wind_test"          # Zero-shot 原始测试集所在目录
MODEL_DIR = "./saved_models"           # 存放 scaler 和 .pth 的目录
OUTPUT_DIR = "./wind_predictions_2"      # 预测结果输出目录（自动创建）

SEQ_LENGTH = 100                        # 必须与训练时保持一致
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DRONE_MASS_KG = 2.0643

FEATURES = ['quat_w', 'quat_x', 'quat_y', 'quat_z', 'vel_x', 'vel_y', 'vel_z',
            'gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z',
            'motor_1', 'motor_2', 'motor_3', 'motor_4', 'ekf2_e', 'ekf2_n']

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 2. 网络结构定义 (必须与训练时完全一致，才能加载权重)
# ==========================================
class Chomp1d(nn.Module):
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
            dilation_size = 2 ** i
            in_channels = input_size if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)]
        self.tcn = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], output_size)

    def forward(self, x):
        y1 = self.tcn(x)
        out = self.linear(y1[:, :, -1])
        return out

# ==========================================
# 3. 独立推理逻辑
# ==========================================
def main():
    print(f"🔥 使用计算设备: {DEVICE}")
    
    # 1. 加载归一化模型和网络权重
    try:
        feature_scaler = joblib.load(os.path.join(MODEL_DIR, "feature_scaler.pkl"))
        target_scaler = joblib.load(os.path.join(MODEL_DIR, "target_scaler.pkl"))
        
        model = TCNHybridModel().to(DEVICE)
        model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "tcn_hybrid_model.pth"), map_location=DEVICE))
        model.eval()
        print("✅ 成功加载 TCN 模型权重与数据缩放器！")
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return

    test_files = glob.glob(os.path.join(TEST_DATA_DIR, "*.csv"))
    if not test_files:
        print(f"⚠️ 未在 {TEST_DATA_DIR} 目录下找到测试集 CSV！")
        return

    print("\n" + "="*50)
    print("🚀 开始 Zero-Shot 测试与结果导出")
    print("="*50)

    for f in test_files:
        filename = os.path.basename(f)
        df = pd.read_csv(f)
        
        # 修复 Pandas 报错：使用最新语法 ffill() 和 bfill()
        df.ffill(inplace=True)
        df.bfill(inplace=True)
        
        # 提取真值与 EKF2 基准
        truth_x = df['truth_x'].values
        truth_y = df['truth_y'].values
        truth_z = df['truth_z'].values   # 【新增】提取 Z 轴真值
        ekf2_e = df['ekf2_e'].values
        ekf2_n = df['ekf2_n'].values
        time_sys = df['system_time'].values
        
        motor_cols = ['motor_1', 'motor_2', 'motor_3', 'motor_4']
        for m in motor_cols:
            df[m] = (df[m] ** 2) / DRONE_MASS_KG
        # 提取并归一化特征
        x_raw = df[FEATURES].values
        x_scaled = feature_scaler.transform(x_raw)
        
        # 构建滑动窗口 (为了加速，我们将整个文件的窗口一次性送入 GPU)
        X_test = []
        for i in range(len(x_scaled) - SEQ_LENGTH + 1):
            X_test.append(x_scaled[i : i + SEQ_LENGTH])
            
        X_test = np.array(X_test, dtype=np.float32)
        X_test = np.transpose(X_test, (0, 2, 1)) # 变为 (Batch, Channels, Seq_Len)
        
        # 批量推理 (如果显存不够可以分批，但 4070 跑几千行游刃有余)
        with torch.no_grad():
            X_tensor = torch.tensor(X_test).to(DEVICE)
            pred_residual_scaled = model(X_tensor).cpu().numpy()
            
        # 还原真实的 m/s 残差
        pred_residual = target_scaler.inverse_transform(pred_residual_scaled)
        
        # 混合模型终极公式：混合预测 = EKF2估计 + TCN残差
        # 注意：索引对齐。由于送入了长度为 50 的窗口，第一个预测值对应的是第 50 个时刻 (索引 49)
        ekf2_e_aligned = ekf2_e[SEQ_LENGTH - 1:]
        ekf2_n_aligned = ekf2_n[SEQ_LENGTH - 1:]
        true_x_aligned = truth_x[SEQ_LENGTH - 1:]
        true_y_aligned = truth_y[SEQ_LENGTH - 1:]
        true_z_aligned = truth_z[SEQ_LENGTH - 1:]
        time_aligned = time_sys[SEQ_LENGTH - 1:]
        
        final_pred_x = ekf2_e_aligned + pred_residual[:, 0]
        final_pred_y = ekf2_n_aligned + pred_residual[:, 1]
        final_pred_z = 0.0 + pred_residual[:, 2]
        
        # 计算 RMSE
        rmse_x = np.sqrt(np.mean((final_pred_x - true_x_aligned)**2))
        rmse_y = np.sqrt(np.mean((final_pred_y - true_y_aligned)**2))
        rmse_z = np.sqrt(np.mean((final_pred_z - true_z_aligned)**2)) # 【新增】计算 Z 轴误差

        print(f"\n📊 文件: {filename}")
        print(f"   ➤ East(X) RMSE: {rmse_x:.4f} m/s")
        print(f"   ➤ North(Y) RMSE: {rmse_y:.4f} m/s")
        print(f"   ➤ Up(Z)   RMSE: {rmse_z:.4f} m/s")  # 【新增】打印 Z 轴误差

        # 将结果保存为新的 CSV 供画图使用
        res_df = pd.DataFrame({
            'system_time': time_aligned,
            'truth_x': true_x_aligned, 'ekf2_e': ekf2_e_aligned, 'tcn_pred_x': final_pred_x,
            'truth_y': true_y_aligned, 'ekf2_n': ekf2_n_aligned, 'tcn_pred_y': final_pred_y,
            'truth_z': true_z_aligned, 'ekf2_z': 0.0,            'tcn_pred_z': final_pred_z
        })
        
        out_path = os.path.join(OUTPUT_DIR, filename.replace(".csv", "_prediction.csv"))
        res_df.to_csv(out_path, index=False)
        print(f"   💾 预测结果已保存至: {out_path}")

if __name__ == "__main__":
    main()