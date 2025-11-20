"""
测试修复版本的统一多模态卒中分诊模型
使用简化的CNN架构，避免MONAI API问题
"""

import torch
import numpy as np
import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_model_creation():
    """测试模型创建"""
    print("🧪 测试修复版本模型创建...")
    
    try:
        from fixed_unified_model import create_model
        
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
        print(f"✅ 修复版本模型创建成功，参数数量: {sum(p.numel() for p in model.parameters()):,}")
        
        return model
        
    except Exception as e:
        print(f"❌ 修复版本模型创建失败: {e}")
        return None

def test_model_forward():
    """测试模型前向传播"""
    print("\n🧪 测试修复版本模型前向传播...")
    
    try:
        from fixed_unified_model import create_model
        
        # 创建模型
        config = {
            'ncct_channels': 1,
            'cta_channels': 1,
            'ctp_channels': 1,
            'feature_size': 48,
            'num_classes': 2,
            'dropout_rate': 0.1
        }
        
        model = create_model(config)
        model.eval()
        
        # 创建测试数据
        batch_size = 1
        ncct_input = torch.randn(batch_size, 1, 96, 96, 96)
        cta_input = torch.randn(batch_size, 1, 96, 96, 96)
        ctp_input = torch.randn(batch_size, 1, 16, 96, 96, 96)
        
        print(f"📊 输入数据形状:")
        print(f"  NCCT: {ncct_input.shape}")
        print(f"  CTA: {cta_input.shape}")
        print(f"  CTP: {ctp_input.shape}")
        
        # 前向传播
        with torch.no_grad():
            outputs = model(ncct_input, cta_input, ctp_input)
        
        print(f"📊 输出数据形状:")
        print(f"  分割: {outputs['segmentation'].shape}")
        print(f"  检测: {outputs['detection'].shape}")
        print(f"  评分: {outputs['scoring'].shape}")
        
        print("✅ 修复版本前向传播成功")
        return True
        
    except Exception as e:
        print(f"❌ 修复版本前向传播失败: {e}")
        return False

def test_loss_computation():
    """测试损失计算"""
    print("\n🧪 测试修复版本损失计算...")
    
    try:
        from fixed_unified_model import create_model
        
        # 创建模型
        config = {
            'ncct_channels': 1,
            'cta_channels': 1,
            'ctp_channels': 1,
            'feature_size': 48,
            'num_classes': 2,
            'dropout_rate': 0.1
        }
        
        model = create_model(config)
        
        # 创建测试数据
        batch_size = 1
        ncct_input = torch.randn(batch_size, 1, 96, 96, 96)
        cta_input = torch.randn(batch_size, 1, 96, 96, 96)
        ctp_input = torch.randn(batch_size, 1, 16, 96, 96, 96)
        
        # 创建目标数据
        targets = {
            'segmentation': torch.randint(0, 2, (batch_size, 96, 96, 96)).float(),
            'detection': torch.randint(0, 2, (batch_size, 1)),
            'scoring': torch.randn(batch_size, 1)
        }
        
        # 前向传播
        outputs = model(ncct_input, cta_input, ctp_input)
        
        # 计算损失
        losses = model.compute_loss(outputs, targets)
        
        print(f"📊 损失值:")
        print(f"  总损失: {losses['total_loss'].item():.4f}")
        print(f"  分割损失: {losses['seg_loss'].item():.4f}")
        print(f"  检测损失: {losses['det_loss'].item():.4f}")
        print(f"  评分损失: {losses['score_loss'].item():.4f}")
        print(f"  一致性损失: {losses['consistency_loss'].item():.4f}")
        
        print("✅ 修复版本损失计算成功")
        return True
        
    except Exception as e:
        print(f"❌ 修复版本损失计算失败: {e}")
        return False

def test_inference():
    """测试推理功能"""
    print("\n🧪 测试修复版本推理功能...")
    
    try:
        from fixed_unified_model import create_model, StrokeTriageInference
        
        # 创建模型
        config = {
            'ncct_channels': 1,
            'cta_channels': 1,
            'ctp_channels': 1,
            'feature_size': 48,
            'num_classes': 2,
            'dropout_rate': 0.1
        }
        
        model = create_model(config)
        model.eval()
        
        # 创建推理器
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        inference = StrokeTriageInference(model, device)
        
        # 创建测试数据
        ncct_input = torch.randn(1, 1, 96, 96, 96).to(device)
        cta_input = torch.randn(1, 1, 96, 96, 96).to(device)
        ctp_input = torch.randn(1, 1, 16, 96, 96, 96).to(device)
        
        # 推理
        with torch.no_grad():
            predictions = inference.predict(ncct_input, cta_input, ctp_input)
            report = inference.generate_report(predictions)
        
        print(f"📊 推理结果:")
        print(f"  LVO检测: {report['lvo_detected']}")
        print(f"  LVO概率: {report['lvo_probability']:.3f}")
        print(f"  侧支评分: {report['collateral_score']:.3f}")
        print(f"  梗死体积: {report['lesion_volume']}")
        print(f"  风险等级: {report['risk_level']}")
        
        print("✅ 修复版本推理功能成功")
        return True
        
    except Exception as e:
        print(f"❌ 修复版本推理功能失败: {e}")
        return False

def test_gradient_flow():
    """测试梯度流"""
    print("\n🧪 测试修复版本梯度流...")
    
    try:
        from fixed_unified_model import create_model
        
        # 创建模型
        config = {
            'ncct_channels': 1,
            'cta_channels': 1,
            'ctp_channels': 1,
            'feature_size': 48,
            'num_classes': 2,
            'dropout_rate': 0.1
        }
        
        model = create_model(config)
        model.train()
        
        # 创建测试数据
        ncct_input = torch.randn(1, 1, 96, 96, 96, requires_grad=True)
        cta_input = torch.randn(1, 1, 96, 96, 96, requires_grad=True)
        ctp_input = torch.randn(1, 1, 16, 96, 96, 96, requires_grad=True)
        
        # 创建目标数据
        targets = {
            'segmentation': torch.randint(0, 2, (1, 96, 96, 96)).float(),
            'detection': torch.randint(0, 2, (1, 1)),
            'scoring': torch.randn(1, 1)
        }
        
        # 前向传播
        outputs = model(ncct_input, cta_input, ctp_input)
        
        # 计算损失
        losses = model.compute_loss(outputs, targets)
        
        # 反向传播
        losses['total_loss'].backward()
        
        # 检查梯度
        has_gradients = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        
        if has_gradients:
            print("✅ 修复版本梯度流正常")
            return True
        else:
            print("❌ 修复版本梯度流异常")
            return False
        
    except Exception as e:
        print(f"❌ 修复版本梯度流测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("🚀 开始测试修复版本统一多模态卒中分诊模型")
    print("=" * 60)
    
    # 测试结果
    test_results = []
    
    # 1. 测试模型创建
    model = test_model_creation()
    test_results.append(model is not None)
    
    # 2. 测试前向传播
    forward_success = test_model_forward()
    test_results.append(forward_success)
    
    # 3. 测试损失计算
    loss_success = test_loss_computation()
    test_results.append(loss_success)
    
    # 4. 测试推理功能
    inference_success = test_inference()
    test_results.append(inference_success)
    
    # 5. 测试梯度流
    gradient_success = test_gradient_flow()
    test_results.append(gradient_success)
    
    # 总结
    print("\n" + "=" * 60)
    print("📊 修复版本测试结果总结:")
    print("=" * 60)
    
    test_names = [
        "模型创建",
        "前向传播", 
        "损失计算",
        "推理功能",
        "梯度流"
    ]
    
    for i, (name, result) in enumerate(zip(test_names, test_results)):
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{i+1}. {name}: {status}")
    
    passed_tests = sum(test_results)
    total_tests = len(test_results)
    
    print(f"\n📈 总体结果: {passed_tests}/{total_tests} 测试通过")
    
    if passed_tests == total_tests:
        print("🎉 所有测试通过！修复版本模型可以正常使用。")
        print("🔹 使用简化的CNN架构，避免了MONAI API问题")
        print("🔹 保持了统一多模态学习的核心功能")
    else:
        print("⚠️  部分测试失败，请检查模型实现。")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
