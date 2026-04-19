import os
import glob
import re
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

# ==========================================
# 1. 配置项
# ==========================================
DATA_DIR = "./wind_data"               # 你存放这38个CSV的文件夹
OUTPUT_DIR = "./cleaned_data"          # 清洗后输出的文件夹
MODEL_DIR = "./saved_models"           # 保存 StandardScaler 归一化模型的文件夹

DRONE_MASS_KG = 2.0643
# 丢弃每组数据前 N 秒 (让无人机起飞稳定，EKF2滤波器收敛)
DROP_FIRST_N_SECONDS = 5.0  

# 定义神经网络的输入特征 (剔除 pos_x, pos_y, pos_z，保留物理动力学特征)
FEATURES = [
    'quat_w', 'quat_x', 'quat_y', 'quat_z',
    'vel_x', 'vel_y', 'vel_z',
    'gyro_x', 'gyro_y', 'gyro_z',
    'accel_x', 'accel_y', 'accel_z',
    'motor_1', 'motor_2', 'motor_3', 'motor_4',
    'ekf2_e', 'ekf2_n'  # 将EKF2的估计值也作为 TCN 的输入特征
]

# 定义网络需要预测的目标标签 (我们将预测残差)
TARGETS = ['residual_x', 'residual_y', 'residual_z']

def setup_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

def parse_filename(filename):
    """
    用正则表达式解析文件名，提取模式、风速、湍流度 (支持负号)
    例如: windtest_turbulent_6_0_0_0.2.csv -> ('turbulent', 6.0, 0.0, 0.0, 0.2)
    例如: windtest_constant_0_-4_0.csv -> ('constant', 0.0, -4.0, 0.0, 0.0)
    """
    # 正则表达式解释：匹配 mode, 匹配可能有负号的浮点数 x, y, z, 以及可选的湍流度 ti
    pattern = r"windtest_(?P<mode>[a-z]+)_(?P<x>-?[\d\.]+)_(?P<y>-?[\d\.]+)_(?P<z>-?[\d\.]+)(?:_(?P<ti>[\d\.]+))?\.csv"
    match = re.match(pattern, filename)
    
    if match:
        d = match.groupdict()
        mode = d['mode']
        x, y, z = float(d['x']), float(d['y']), float(d['z'])
        ti = float(d['ti']) if d['ti'] is not None else 0.0
        return mode, x, y, z, ti
    else:
        print(f"⚠️ 文件名解析失败，请检查格式: {filename}")
        return None, None, None, None, None

def process_file(filepath):
    """处理单个 CSV 文件：切除瞬态，计算残差，清洗数据"""
    df = pd.read_csv(filepath)
    filename = os.path.basename(filepath)
    mode, x, y, z, ti = parse_filename(filename)
    
    if mode is None:
        return None
    
    # 1. 前向填充可能的 NaN (通信丢包引起)
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    # 2. 切除起飞瞬态 (基于 absolute timestamp)
    # timestamp 单位是微秒 (us)
    start_time_us = df['timestamp'].iloc[0]
    df['time_sec'] = (df['timestamp'] - start_time_us) / 1e6
    df = df[df['time_sec'] >= DROP_FIRST_N_SECONDS].copy()
    
    # 3. 构建残差 Label (Physics-Informed Hybrid Model 的核心!)
    # X 轴风速对应 ekf2_e (East)
    # Y 轴风速对应 ekf2_n (North)
    df['residual_x'] = df['truth_x'] - df['ekf2_e']
    df['residual_y'] = df['truth_y'] - df['ekf2_n']
    df['residual_z'] = df['truth_z'] - 0.0

    motor_cols = ['motor_1', 'motor_2', 'motor_3', 'motor_4']
    for m in motor_cols:
        # 将原始的 rad/s 转化为: (rad/s)^2 / kg
        df[m] = (df[m] ** 2) / DRONE_MASS_KG
    
    # 4. 加入元数据标记，方便后续拆分训练集和测试集
    df['mode'] = mode
    df['base_x'] = x
    df['base_y'] = y
    df['base_z'] = z
    df['ti'] = ti
    df['source_file'] = filename
    
    return df

def main():
    setup_dirs()
    print("🚀 开始读取并清洗数据...")
    
    csv_files = glob.glob(os.path.join(DATA_DIR, "windtest_*.csv"))
    all_dataframes = []
    
    for f in csv_files:
        df = process_file(f)
        if df is not None:
            all_dataframes.append(df)
            print(f"✅ 处理完成: {os.path.basename(f)} | 剩余有效行数: {len(df)}")
            
    # 合并所有数据
    master_df = pd.concat(all_dataframes, ignore_index=True)
    print(f"\n📊 汇总完毕！总有效数据行数: {len(master_df)}")
    
    # ==========================================
    # 数据归一化 (Standardization)
    # ==========================================
    print("\n⚙️ 正在进行特征与标签归一化...")
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    
    # 提取特征和标签
    X_unscaled = master_df[FEATURES].values
    Y_unscaled = master_df[TARGETS].values
    
    # 拟合并转换数据
    X_scaled = feature_scaler.fit_transform(X_unscaled)
    Y_scaled = target_scaler.fit_transform(Y_unscaled)
    
    # 将归一化后的数据写回 DataFrame (加后缀 _scaled)
    for i, col in enumerate(FEATURES):
        master_df[f"{col}_scaled"] = X_scaled[:, i]
        
    for i, col in enumerate(TARGETS):
        master_df[f"{col}_scaled"] = Y_scaled[:, i]
        
    # 保存归一化模型 (训练和推理时必须用同一个)
    joblib.dump(feature_scaler, os.path.join(MODEL_DIR, "feature_scaler.pkl"))
    joblib.dump(target_scaler, os.path.join(MODEL_DIR, "target_scaler.pkl"))
    
    # ==========================================
    # 数据保存 (按文件/模式切分保存，方便后续建立 PyTorch Dataset)
    # ==========================================
    print("\n💾 正在保存清洗后的数据...")
    
    # 我们按原文件分别保存，这样后续在 PyTorch 里生成时序窗口 (Sliding Window) 
    # 时，就不会把文件A的末尾和文件B的开头错误地拼凑在一起。
    grouped = master_df.groupby('source_file')
    for source_file, group in grouped:
        output_filename = source_file.replace(".csv", "_cleaned.csv")
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        group.to_csv(output_path, index=False)
        
    print(f"🎉 全部完成！清洗后的数据保存在 '{OUTPUT_DIR}'，归一化模型保存在 '{MODEL_DIR}'")

if __name__ == "__main__":
    main()