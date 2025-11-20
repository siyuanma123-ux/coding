"""
测试轻量级统一多模态卒中分诊模型
减少内存使用，适配资源受限环境
"""

import torch
import numpy as np
import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_lightweight_model_creation():
    """测试轻量级模型创建"""
    print("🧪 测试轻量级模型创建...")
    
    try:
        from lightweight_model import create_lightweight_model
        
        # 创建模型配置
        config = {
            'ncct_channels': 1,
            'cta_channels': 1,
            'ctp_channels': 1,
            'feature_size': 24,
            'num_classes': 2
        }
        
        # 创建模型
        model = create_lightweight_model(config)
        print(f"✅ 轻量级模型创建成功，参数数量: {sum(p.numel() for p in model.parameters()):,}")
        
        return model
        
    except Exception as e:
        print(f"❌ 轻量级模型创建失败: {e}")
        return None

def test_lightweight_model_forward():
    """测试轻量级模型前向传播"""
    print("\n🧪 测试轻量级模型前向传播...")
    
    try:
        from lightweight_model import create_lightweight_model
        
        # 创建模型
        config = {
            'ncct_channels': 1,
            'cta_channels': 1,
            'ctp_channels': 1,
            'feature_size': 24,
            'num_classes': 2
        }
        
        model = create_lightweight_model(config)
        model.eval()
        
        # 创建测试数据（减小尺寸）
        batch_size = 1
        ncct_input = torch.randn(batch_size, 1, 48, 48, 48)  # 减小尺寸
        cta_input = torch.randn(batch_size, 1, 48, 48, 48)
        ctp_input = torch.randn(batch_size, 1, 8, 48, 48, 48)  # 减少时间点
        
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
        
        print("✅ 轻量级前向传播成功")
        return True
        
    except Exception as e:
        print(f"❌ 轻量级前向传播失败: {e}")
        return False

def test_lightweight_loss_computation():
    """测试轻量级损失计算"""
    print("\n🧪 测试轻量级损失计算...")
    
    try:
        from lightweight_model import create_lightweight_model
        
        # 创建模型
        config = {
            'ncct_channels': 1,
            'cta_channels': 1,
            'ctp_channels': 1,
            'feature_size': 24,
            'num_classes': 2
        }
        
        model = create_lightweight_model(config)
        
        # 创建测试数据
        batch_size = 1
        ncct_input = torch.randn(batch_size, 1, 48, 48, 48)
        cta_input = torch.randn(batch_size, 1, 48, 48, 48)
        ctp_input = torch.randn(batch_size, 1, 8, 48, 48, 48)
        
        # 创建目标数据
        targets = {
            'segmentation': torch.randint(0, 2, (batch_size, 48, 48, 48)).float(),
            'detection': torch.randint(0, 2, (batch_size,)),  # 修复：去掉多余的维度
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
        
        print("✅ 轻量级损失计算成功")
        return True
        
    except Exception as e:
        print(f"❌ 轻量级损失计算失败: {e}")
        return False

def test_lightweight_inference():
    """测试轻量级推理功能"""
    print("\n🧪 测试轻量级推理功能...")
    
    try:
        from lightweight_model import create_lightweight_model, LightweightInference
        
        # 创建模型
        config = {
            'ncct_channels': 1,
            'cta_channels': 1,
            'ctp_channels': 1,
            'feature_size': 24,
            'num_classes': 2
        }
        
        model = create_lightweight_model(config)
        model.eval()
        
        # 创建推理器
        device = torch.device('cpu')  # 使用CPU
        inference = LightweightInference(model, device)
        
        # 创建测试数据
        ncct_input = torch.randn(1, 1, 48, 48, 48).to(device)
        cta_input = torch.randn(1, 1, 48, 48, 48).to(device)
        ctp_input = torch.randn(1, 1, 8, 48, 48, 48).to(device)
        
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
        
        print("✅ 轻量级推理功能成功")
        return True
        
    except Exception as e:
        print(f"❌ 轻量级推理功能失败: {e}")
        return False

def test_lightweight_gradient_flow():
    """测试轻量级梯度流"""
    print("\n🧪 测试轻量级梯度流...")
    
    try:
        from lightweight_model import create_lightweight_model
        
        # 创建模型
        config = {
            'ncct_channels': 1,
            'cta_channels': 1,
            'ctp_channels': 1,
            'feature_size': 24,
            'num_classes': 2
        }
        
        model = create_lightweight_model(config)
        model.train()
        
        # 创建测试数据
        ncct_input = torch.randn(1, 1, 48, 48, 48, requires_grad=True)
        cta_input = torch.randn(1, 1, 48, 48, 48, requires_grad=True)
        ctp_input = torch.randn(1, 1, 8, 48, 48, 48, requires_grad=True)
        
        # 创建目标数据
        targets = {
            'segmentation': torch.randint(0, 2, (1, 48, 48, 48)).float(),
            'detection': torch.randint(0, 2, (1,)),  # 修复：去掉多余的维度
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
            print("✅ 轻量级梯度流正常")
            return True
        else:
            print("❌ 轻量级梯度流异常")
            return False
        
    except Exception as e:
        print(f"❌ 轻量级梯度流测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("🚀 开始测试轻量级统一多模态卒中分诊模型")
    print("=" * 60)
    
    # 测试结果
    test_results = []
    
    # 1. 测试模型创建
    model = test_lightweight_model_creation()
    test_results.append(model is not None)
    
    # 2. 测试前向传播
    forward_success = test_lightweight_model_forward()
    test_results.append(forward_success)
    
    # 3. 测试损失计算
    loss_success = test_lightweight_loss_computation()
    test_results.append(loss_success)
    
    # 4. 测试推理功能
    inference_success = test_lightweight_inference()
    test_results.append(inference_success)
    
    # 5. 测试梯度流
    gradient_success = test_lightweight_gradient_flow()
    test_results.append(gradient_success)
    
    # 总结
    print("\n" + "=" * 60)
    print("📊 轻量级测试结果总结:")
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
        print("🎉 所有测试通过！轻量级模型可以正常使用。")
        print("🔹 使用轻量级CNN架构，减少内存使用")
        print("🔹 保持了统一多模态学习的核心功能")
        print("🔹 适配资源受限环境")
    else:
        print("⚠️  部分测试失败，请检查模型实现。")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
