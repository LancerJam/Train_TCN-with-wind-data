import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ==========================================
# 1. 绘图全局设置 (符合学术期刊标准)
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['lines.linewidth'] = 2.0
# 你的Loss图是蓝色的，我们采用经典的学术配色：
# 真值(Truth) = 黑色虚线
# EKF2基准 = 绿色实线
# TCN预测 = 蓝色实线 (与你的Loss图呼应)
COLOR_TRUTH = 'k'
COLOR_EKF2 = '#2ca02c'
COLOR_TCN = '#1f77b4'

DATA_DIR = "./wind_predictions_2"
OUTPUT_DIR = "./paper_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def parse_filename(filename):
    """解析文件名，用于图表标题"""
    name = filename.replace("_prediction.csv", "")
    parts = name.split('_')
    mode = parts[1].capitalize() # Constant, Cycle, Turbulent
    return mode, name

def calculate_rmse(true_val, pred_val):
    return np.sqrt(np.mean((pred_val - true_val)**2))

def plot_time_series(df, filename):
    """绘制单组数据的时序三线对比图 (包含 X 和 Y 轴)"""
    mode, title_name = parse_filename(filename)
    
    # 将时间戳(纳秒)转换为从0开始的秒数
    time_sec = (df['system_time'] - df['system_time'].iloc[0]) / 1e9
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # --- X 轴风速对比 ---
    ax1.plot(time_sec, df['truth_x'], linestyle='--', color=COLOR_TRUTH, label='Ground Truth')
    ax1.plot(time_sec, df['ekf2_e'], linestyle='-', color=COLOR_EKF2, alpha=0.8, label='EKF2 Estimation')
    ax1.plot(time_sec, df['tcn_pred_x'], linestyle='-', color=COLOR_TCN, alpha=0.9, label='TCN Prediction (Ours)')
    ax1.set_ylabel('X-Axis Wind Speed (m/s)', fontweight='bold')
    ax1.set_title(f'[{mode} Wind] Velocity Tracking - {title_name}', fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper right')
    
    # --- Y 轴风速对比 ---
    ax2.plot(time_sec, df['truth_y'], linestyle='--', color=COLOR_TRUTH, label='Ground Truth')
    ax2.plot(time_sec, df['ekf2_n'], linestyle='-', color=COLOR_EKF2, alpha=0.8, label='EKF2 Estimation')
    ax2.plot(time_sec, df['tcn_pred_y'], linestyle='-', color=COLOR_TCN, alpha=0.9, label='TCN Prediction (Ours)')
    ax2.set_ylabel('Y-Axis Wind Speed (m/s)', fontweight='bold')
    ax2.set_xlabel('Time (s)', fontweight='bold')
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"TimeSeries_{title_name}.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')  # 300 DPI 满足期刊要求
    plt.close()
    print(f"✅ 生成时序图: {out_path}")

def plot_rmse_bar_chart(summary_data):
    """绘制 Constant 和 Turbulent 组别的 RMSE 对比柱状图"""
    if not summary_data:
        return
        
    labels = [d['name'] for d in summary_data]
    ekf2_rmse = [np.mean([d['ekf2_rmse_x'], d['ekf2_rmse_y']]) for d in summary_data]
    tcn_rmse = [np.mean([d['tcn_rmse_x'], d['tcn_rmse_y']]) for d in summary_data]
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    rects1 = ax.bar(x - width/2, ekf2_rmse, width, label='EKF2 Baseline', color=COLOR_EKF2, alpha=0.8)
    rects2 = ax.bar(x + width/2, tcn_rmse, width, label='TCN Hybrid (Ours)', color=COLOR_TCN, alpha=0.9)
    
    ax.set_ylabel('Mean RMSE (m/s)', fontweight='bold')
    ax.set_title('Overall RMSE Comparison across Different Scenarios (Constant & Turbulent)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "RMSE_Comparison_BarChart.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 生成误差对比柱状图: {out_path}")

def main():
    print("🚀 开始生成学术图表...")
    csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    
    if not csv_files:
        print(f"⚠️ 未在 {DATA_DIR} 找到预测结果文件！")
        return
        
    summary_data = []
    
    for f in csv_files:
        filename = os.path.basename(f)
        df = pd.read_csv(f)
        mode, _ = parse_filename(filename)
        
        # 1. 为每组数据生成时序跟踪曲线图
        plot_time_series(df, filename)
        
        # 2. 如果是恒定风或湍流风，提取 RMSE 准备画柱状图
        if mode in ['Constant', 'Turbulent']:
            ekf2_rmse_x = calculate_rmse(df['truth_x'], df['ekf2_e'])
            tcn_rmse_x = calculate_rmse(df['truth_x'], df['tcn_pred_x'])
            ekf2_rmse_y = calculate_rmse(df['truth_y'], df['ekf2_n'])
            tcn_rmse_y = calculate_rmse(df['truth_y'], df['tcn_pred_y'])
            
            # 为了图表美观，截取文件名的核心部分
            short_name = filename.replace("windtest_", "").replace("_prediction.csv", "")
            
            summary_data.append({
                'name': short_name,
                'ekf2_rmse_x': ekf2_rmse_x, 'tcn_rmse_x': tcn_rmse_x,
                'ekf2_rmse_y': ekf2_rmse_y, 'tcn_rmse_y': tcn_rmse_y
            })
            
    # 3. 生成宏观统计对比柱状图
    plot_rmse_bar_chart(summary_data)
    print("\n🎉 所有图表已生成完毕，请查看 ./paper_figures 文件夹！")

if __name__ == "__main__":
    main()