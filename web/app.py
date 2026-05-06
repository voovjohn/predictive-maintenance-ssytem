"""
预测性维护系统 - Web应用
提供Web界面展示设备状态和预测结果。
"""

from flask import Flask, render_template, jsonify, request
import pandas as pd
from datetime import datetime, timedelta
import json
import os
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_simulation import DataSimulator
from src.data_processing import DataProcessor
from src.prediction import Predictor

app = Flask(__name__, 
           template_folder=os.path.join(os.path.dirname(__file__), 'templates'),
           static_folder=os.path.join(os.path.dirname(__file__), 'static'))

# 初始化组件
simulator = DataSimulator()
processor = DataProcessor()
predictor = Predictor()

# 模拟设备数据存储
device_data = {}

@app.route('/')
def dashboard():
    """主仪表板"""
    return render_template('dashboard.html')

@app.route('/api/devices')
def get_devices():
    """获取设备列表"""
    devices = [
        {'id': 'transformer_01', 'type': 'transformer', 'location': '主变电所'},
        {'id': 'compressor_01', 'type': 'compressor', 'location': '冷冻站'},
        {'id': 'pump_01', 'type': 'pump', 'location': '循环水泵房'},
        {'id': 'switchgear_01', 'type': 'switchgear', 'location': '配电室'}
    ]
    return jsonify(devices)

@app.route('/api/device/<device_id>/data')
def get_device_data(device_id):
    """获取设备实时数据"""
    device_type = device_id.split('_')[0]

    # 生成或获取设备数据
    if device_id not in device_data:
        # 模拟生成数据
        data = simulator.generate_normal_data(device_type, 24)
        device_data[device_id] = data

    data = device_data[device_id]

    # 获取最新数据
    latest = data.tail(10).to_dict('records')

    return jsonify(latest)

@app.route('/api/device/<device_id>/analysis')
def analyze_device(device_id):
    """分析设备健康状态"""
    if device_id not in device_data:
        return jsonify({'error': 'Device data not found'})

    data = device_data[device_id]

    # 进行健康分析
    analysis = predictor.analyze_device_health(data)

    if analysis:
        return jsonify(analysis)
    else:
        return jsonify({'error': 'Analysis failed'})

@app.route('/api/simulate_fault/<device_id>/<fault_type>')
def simulate_fault(device_id, fault_type):
    """模拟设备故障"""
    device_type = device_id.split('_')[0]

    # 生成故障数据
    faulty_data = simulator.generate_faulty_data(device_type, fault_type, 2)  # 2小时故障数据

    # 添加到设备数据
    if device_id in device_data:
        # 合并数据
        device_data[device_id] = pd.concat([device_data[device_id], faulty_data], ignore_index=True)
    else:
        device_data[device_id] = faulty_data

    return jsonify({'status': 'Fault simulated', 'fault_type': fault_type})

@app.route('/api/health_status')
def get_health_status():
    """获取系统整体健康状态"""
    total_devices = 4
    healthy_devices = 3  # 模拟
    warning_devices = 1
    critical_devices = 0

    status = {
        'total': total_devices,
        'healthy': healthy_devices,
        'warning': warning_devices,
        'critical': critical_devices,
        'health_rate': (healthy_devices / total_devices) * 100
    }

    return jsonify(status)

@app.route('/api/alerts')
def get_alerts():
    """获取最新告警信息"""
    alerts = [
        {
            'id': 1,
            'device': 'transformer_01',
            'type': 'warning',
            'message': '变压器温度异常升高',
            'timestamp': datetime.now().isoformat(),
            'severity': 'medium'
        },
        {
            'id': 2,
            'device': 'compressor_01',
            'type': 'info',
            'message': '压缩机运行正常',
            'timestamp': (datetime.now() - timedelta(minutes=30)).isoformat(),
            'severity': 'low'
        }
    ]

    return jsonify(alerts)

if __name__ == '__main__':
    # 创建模板和静态文件夹
    os.makedirs('web/templates', exist_ok=True)
    os.makedirs('web/static', exist_ok=True)

    app.run(debug=True, host='0.0.0.0', port=5000)