"""
统一多模态卒中分诊模型演示脚本
展示如何使用训练好的模型进行推理
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import logging

# 导入统一模型
from unified_multimodal_stroke_triage import (
    UnifiedMultimodalStrokeTriage,
    StrokeTriageInference,
    create_model
)

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_demo_data():
    """创建演示数据"""
    logger.info("创建演示数据...")
    
    # 创建模拟的NCCT数据 (96x96x96)
    ncct_data = torch.randn(1, 1, 96, 96, 96)
    
    # 创建模拟的CTA数据 (96x96x96)
    cta_data = torch.randn(1, 1, 96, 96, 96)
    
    # 创建模拟的CTP数据 (16个时间点, 96x96x96)
    ctp_data = torch.randn(1, 1, 16, 96, 96, 96)
    
    return ncct_data, cta_data, ctp_data

def visualize_results(predictions, save_path=None):
    """可视化推理结果"""
    logger.info("可视化推理结果...")
    
    # 创建子图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('统一多模态卒中分诊结果', fontsize=16, fontweight='bold')
    
    # 1. 分割结果 (中间切片)
    seg_pred = predictions['segmentation'][0, 1].cpu().numpy()
    middle_slice = seg_pred.shape[2] // 2
    axes[0, 0].imshow(seg_pred[:, :, middle_slice], cmap='hot')
    axes[0, 0].set_title('梗死区域分割 (中间切片)')
    axes[0, 0].axis('off')
    
    # 2. 分割结果 (冠状面)
    axes[0, 1].imshow(seg_pred[:, middle_slice, :], cmap='hot')
    axes[0, 1].set_title('梗死区域分割 (冠状面)')
    axes[0, 1].axis('off')
    
    # 3. 分割结果 (矢状面)
    axes[0, 2].imshow(seg_pred[middle_slice, :, :], cmap='hot')
    axes[0, 2].set_title('梗死区域分割 (矢状面)')
    axes[0, 2].axis('off')
    
    # 4. LVO检测概率
    det_pred = predictions['detection'][0].cpu().numpy()
    axes[1, 0].bar(['无LVO', '有LVO'], det_pred)
    axes[1, 0].set_title(f'LVO检测概率\n无LVO: {det_pred[0]:.3f}, 有LVO: {det_pred[1]:.3f}')
    axes[1, 0].set_ylabel('概率')
    
    # 5. 侧支循环评分
    score_pred = predictions['scoring'][0].cpu().numpy()
    axes[1, 1].bar(['侧支评分'], score_pred)
    axes[1, 1].set_title(f'侧支循环评分: {score_pred[0]:.3f}')
    axes[1, 1].set_ylabel('评分 (0-1)')
    axes[1, 1].set_ylim(0, 1)
    
    # 6. 综合评估
    lvo_prob = det_pred[1]
    collateral_score = score_pred[0]
    
    # 风险评估
    if lvo_prob > 0.5 and collateral_score < 0.3:
        risk_level = "高风险"
        risk_color = "red"
    elif lvo_prob > 0.5 and collateral_score >= 0.3:
        risk_level = "中风险"
        risk_color = "orange"
    else:
        risk_level = "低风险"
        risk_color = "green"
    
    axes[1, 2].text(0.5, 0.5, f'风险评估: {risk_level}', 
                    ha='center', va='center', fontsize=14, 
                    color=risk_color, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
    axes[1, 2].set_title('综合评估')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"结果已保存到: {save_path}")
    
    plt.show()

def run_demo_inference():
    """运行演示推理"""
    logger.info("开始演示推理...")
    
    # 1. 创建演示数据
    ncct_data, cta_data, ctp_data = create_demo_data()
    
    # 2. 创建模型配置
    config = {
        'ncct_channels': 1,
        'cta_channels': 1,
        'ctp_channels': 1,
        'feature_size': 48,
        'num_classes': 2,
        'dropout_rate': 0.1
    }
    
    # 3. 创建模型
    logger.info("创建统一多模态模型...")
    model = create_model(config)
    
    # 4. 创建推理器
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    inference = StrokeTriageInference(model, device)
    
    # 5. 移动到设备
    ncct_data = ncct_data.to(device)
    cta_data = cta_data.to(device)
    ctp_data = ctp_data.to(device)
    
    # 6. 推理
    logger.info("执行推理...")
    with torch.no_grad():
        predictions = inference.predict(ncct_data, cta_data, ctp_data)
        
        # 生成报告
        report = inference.generate_report(predictions)
    
    # 7. 打印结果
    logger.info("推理结果:")
    logger.info(f"  LVO检测: {report['lvo_detected']} (概率: {report['lvo_probability']:.3f})")
    logger.info(f"  侧支评分: {report['collateral_score']:.3f}")
    logger.info(f"  梗死体积: {report['lesion_volume']} 体素")
    logger.info(f"  风险等级: {report['risk_level']}")
    
    # 8. 可视化结果
    visualize_results(predictions, save_path='demo_results.png')
    
    # 9. 保存详细结果
    results = {
        'predictions': {
            'segmentation_shape': list(predictions['segmentation'].shape),
            'detection_probs': predictions['detection'][0].cpu().numpy().tolist(),
            'scoring_value': predictions['scoring'][0].cpu().numpy().tolist()
        },
        'report': report
    }
    
    with open('demo_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info("演示推理完成！")
    return results

def demonstrate_model_components():
    """演示模型组件"""
    logger.info("演示模型组件...")
    
    # 创建模型配置
    config = {
        'ncct_channels': 1,
        'cta_channels': 1,
        'ctp_channels': 1,
        'feature_size': 48,
        'num_classes': 2,
        'dropout_rate': 0.1
    }
    
    # 创建模型
    model = create_model(config)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"模型总参数数: {total_params:,}")
    logger.info(f"可训练参数数: {trainable_params:,}")
    
    # 打印模型结构
    logger.info("模型结构:")
    for name, module in model.named_children():
        logger.info(f"  {name}: {module}")
    
    return model

def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("统一多模态卒中分诊系统演示")
    logger.info("=" * 60)
    
    try:
        # 1. 演示模型组件
        logger.info("\n1. 演示模型组件...")
        model = demonstrate_model_components()
        
        # 2. 运行演示推理
        logger.info("\n2. 运行演示推理...")
        results = run_demo_inference()
        
        # 3. 总结
        logger.info("\n" + "=" * 60)
        logger.info("演示完成！")
        logger.info("=" * 60)
        logger.info("生成的文件:")
        logger.info("  - demo_results.png: 可视化结果")
        logger.info("  - demo_results.json: 详细结果")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"演示过程中出现错误: {e}")
        raise

if __name__ == "__main__":
    main()
