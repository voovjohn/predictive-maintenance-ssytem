"""
预测性维护系统 - 模型训练模块
训练机器学习模型用于故障检测和剩余寿命预测。
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

class ModelTrainer:
    def __init__(self):
        self.models_dir = 'models'
        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir)

    def load_training_data(self):
        """加载训练数据"""
        # 正常数据
        normal_data = pd.read_csv('data/transformer_features.csv')

        # 故障数据
        fault_types = ['overheat', 'vibration_fault', 'current_spike', 'pd_fault']
        fault_data_list = []

        for fault in fault_types:
            try:
                fault_df = pd.read_csv(f'data/transformer_{fault}.csv')
                fault_df['label'] = fault
                fault_data_list.append(fault_df)
            except FileNotFoundError:
                print(f"Warning: {fault} data not found")

        # 合并数据
        all_data = normal_data.copy()
        all_data['label'] = 'normal'

        for fault_df in fault_data_list:
            all_data = pd.concat([all_data, fault_df], ignore_index=True)

        return all_data

    def train_fault_detection_model(self, data):
        """训练故障检测模型"""
        # 准备数据
        feature_cols = [col for col in data.columns if col not in ['timestamp', 'device_type', 'label']]
        X = data[feature_cols]
        y = data['label']

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # 训练随机森林模型
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # 评估模型
        y_pred = model.predict(X_test)
        print("Fault Detection Model Performance:")
        print(classification_report(y_test, y_pred))

        # 保存模型
        joblib.dump(model, f'{self.models_dir}/fault_detection_model.pkl')

        return model

    def train_anomaly_detection_model(self, normal_data):
        """训练异常检测模型"""
        feature_cols = [col for col in normal_data.columns if col not in ['timestamp', 'device_type', 'label']]
        X = normal_data[feature_cols]

        # 孤立森林
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        iso_forest.fit(X)

        # 保存模型
        joblib.dump(iso_forest, f'{self.models_dir}/anomaly_detection_model.pkl')

        return iso_forest

    def train_rul_prediction_model(self, degradation_data):
        """训练剩余寿命预测模型"""
        # 这里简化处理，实际需要退化数据
        # 假设有时间序列退化数据
        pass

    def train_all_models(self):
        """训练所有模型"""
        print("Loading training data...")
        data = self.load_training_data()

        print("Training fault detection model...")
        fault_model = self.train_fault_detection_model(data)

        print("Training anomaly detection model...")
        normal_data = data[data['label'] == 'normal']
        anomaly_model = self.train_anomaly_detection_model(normal_data)

        print("All models trained and saved.")

        return fault_model, anomaly_model

if __name__ == '__main__':
    trainer = ModelTrainer()
    trainer.train_all_models()