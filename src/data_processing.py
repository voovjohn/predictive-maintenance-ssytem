"""
预测性维护系统 - 数据处理模块
处理传感器数据，提取特征，进行预处理。
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=0.95)  # 保留95%的方差

    def load_data(self, filename):
        """加载数据"""
        return pd.read_csv(f'data/{filename}.csv')

    def preprocess_data(self, df):
        """数据预处理"""
        # 处理时间戳
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        # 处理缺失值
        df = df.fillna(method='ffill').fillna(method='bfill')

        # 移除异常值（使用IQR方法）
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df[col] = np.clip(df[col], lower_bound, upper_bound)

        return df

    def extract_features(self, df, window_size=60):
        """提取时间序列特征"""
        features = []

        # 滑动窗口特征
        numeric_cols = [col for col in df.columns if col not in ['timestamp', 'device_type']]

        for i in range(window_size, len(df)):
            window = df.iloc[i-window_size:i][numeric_cols]

            feature_row = {
                'timestamp': df.iloc[i]['timestamp'],
                'device_type': df.iloc[i]['device_type']
            }

            # 统计特征
            for col in numeric_cols:
                series = window[col]
                feature_row[f'{col}_mean'] = series.mean()
                feature_row[f'{col}_std'] = series.std()
                feature_row[f'{col}_max'] = series.max()
                feature_row[f'{col}_min'] = series.min()
                feature_row[f'{col}_rms'] = np.sqrt(np.mean(series**2))  # 均方根
                feature_row[f'{col}_kurtosis'] = series.kurtosis()  # 峭度

            features.append(feature_row)

        return pd.DataFrame(features)

    def normalize_features(self, df):
        """特征标准化"""
        feature_cols = [col for col in df.columns if col not in ['timestamp', 'device_type']]
        df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
        return df

    def apply_pca(self, df):
        """主成分分析降维"""
        feature_cols = [col for col in df.columns if col not in ['timestamp', 'device_type']]
        pca_features = self.pca.fit_transform(df[feature_cols])
        pca_df = pd.DataFrame(pca_features, columns=[f'PC{i+1}' for i in range(pca_features.shape[1])])
        result = pd.concat([df[['timestamp', 'device_type']], pca_df], axis=1)
        return result

if __name__ == '__main__':
    processor = DataProcessor()

    # 加载数据
    data = processor.load_data('transformer_normal')

    # 预处理
    data = processor.preprocess_data(data)

    # 提取特征
    features = processor.extract_features(data)

    # 标准化
    features = processor.normalize_features(features)

    # 保存处理后的数据
    features.to_csv('data/transformer_features.csv', index=False)