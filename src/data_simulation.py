"""
预测性维护系统 - 数据模拟模块
模拟动力系统设备的传感器数据，包括温度、振动、电流等。
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

class DataSimulator:
    def __init__(self):
        self.devices = {
            'transformer': ['temperature', 'vibration', 'current', 'voltage', 'pd_intensity'],
            'compressor': ['temperature', 'vibration', 'pressure', 'flow_rate'],
            'pump': ['temperature', 'vibration', 'current', 'pressure'],
            'switchgear': ['temperature', 'pd_intensity', 'current']
        }

    def generate_normal_data(self, device_type, hours=24):
        """生成正常运行数据"""
        data = []
        base_time = datetime.now() - timedelta(hours=hours)

        for i in range(hours * 60):  # 每分钟一个数据点
            timestamp = base_time + timedelta(minutes=i)
            record = {'timestamp': timestamp, 'device_type': device_type}

            for sensor in self.devices[device_type]:
                if sensor == 'temperature':
                    value = np.random.normal(60, 5)  # 正常温度
                elif sensor == 'vibration':
                    value = np.random.normal(2.0, 0.3)  # 正常振动
                elif sensor == 'current':
                    value = np.random.normal(100, 10)  # 正常电流
                elif sensor == 'voltage':
                    value = np.random.normal(380, 5)  # 正常电压
                elif sensor == 'pd_intensity':
                    value = np.random.normal(10, 2)  # 局部放电强度
                elif sensor == 'pressure':
                    value = np.random.normal(5, 0.5)  # 压力
                elif sensor == 'flow_rate':
                    value = np.random.normal(50, 5)  # 流量
                else:
                    value = np.random.normal(50, 5)

                record[sensor] = max(0, value)  # 确保非负

            data.append(record)

        return pd.DataFrame(data)

    def generate_faulty_data(self, device_type, fault_type, hours=24):
        """生成故障数据"""
        df = self.generate_normal_data(device_type, hours)

        if fault_type == 'overheat':
            df['temperature'] += np.random.normal(20, 5)  # 温度升高
        elif fault_type == 'vibration_fault':
            df['vibration'] += np.random.normal(5, 1)  # 振动增加
        elif fault_type == 'current_spike':
            df['current'] += np.random.normal(50, 10)  # 电流异常
        elif fault_type == 'pd_fault':
            df['pd_intensity'] += np.random.normal(30, 5)  # 局部放电增加

        return df

    def save_data(self, df, filename):
        """保存数据到CSV"""
        df.to_csv(f'data/{filename}.csv', index=False)

if __name__ == '__main__':
    simulator = DataSimulator()

    # 生成正常数据
    normal_data = simulator.generate_normal_data('transformer', 168)  # 一周数据
    simulator.save_data(normal_data, 'transformer_normal')

    # 生成故障数据
    faulty_data = simulator.generate_faulty_data('transformer', 'overheat', 24)
    simulator.save_data(faulty_data, 'transformer_overheat')