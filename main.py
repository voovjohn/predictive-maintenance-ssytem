"""
预测性维护系统 - 主程序
启动完整的预测性维护系统，包括数据模拟、模型训练和Web服务。
"""

import os
import sys
from src.data_simulation import DataSimulator
from src.data_processing import DataProcessor
from src.model_training import ModelTrainer
from web.app import app

def setup_system():
    """系统初始化设置"""
    print("🔧 初始化预测性维护系统...")

    # 创建必要的目录
    directories = ['data', 'models', 'web/templates', 'web/static']
    for dir_path in directories:
        os.makedirs(dir_path, exist_ok=True)

    # 生成初始数据
    print("📊 生成模拟数据...")
    simulator = DataSimulator()

    devices = ['transformer', 'compressor', 'pump', 'switchgear']
    for device in devices:
        # 生成正常数据
        normal_data = simulator.generate_normal_data(device, 168)  # 一周数据
        simulator.save_data(normal_data, f'{device}_normal')

        # 生成故障数据
        fault_types = ['overheat', 'vibration_fault', 'current_spike', 'pd_fault']
        for fault in fault_types:
            try:
                faulty_data = simulator.generate_faulty_data(device, fault, 24)
                simulator.save_data(faulty_data, f'{device}_{fault}')
            except:
                pass  # 某些设备可能没有某些传感器

    # 数据处理
    print("🔄 处理数据并提取特征...")
    processor = DataProcessor()

    for device in devices:
        try:
            data = processor.load_data(f'{device}_normal')
            data = processor.preprocess_data(data)
            features = processor.extract_features(data)
            features = processor.normalize_features(features)
            features.to_csv(f'data/{device}_features.csv', index=False)
        except FileNotFoundError:
            print(f"警告: {device} 数据未找到")

    # 训练模型
    print("🤖 训练机器学习模型...")
    trainer = ModelTrainer()
    trainer.train_all_models()

    print("✅ 系统初始化完成！")

def run_web_app():
    """启动Web应用"""
    print("🌐 启动Web服务...")
    print("访问 http://localhost:5000 查看系统")
    app.run(debug=True, host='0.0.0.0', port=5000)

def main():
    """主函数"""
    if len(sys.argv) > 1:
        if sys.argv[1] == 'setup':
            setup_system()
        elif sys.argv[1] == 'web':
            run_web_app()
        elif sys.argv[1] == 'train':
            trainer = ModelTrainer()
            trainer.train_all_models()
        else:
            print("使用方法:")
            print("  python main.py setup    # 初始化系统")
            print("  python main.py web      # 启动Web服务")
            print("  python main.py train    # 重新训练模型")
    else:
        # 默认运行完整系统
        setup_system()
        run_web_app()

if __name__ == '__main__':
    main()