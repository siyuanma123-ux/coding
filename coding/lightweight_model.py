"""
轻量级统一多模态卒中分诊模型
减少内存使用，适配资源受限环境
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from einops import rearrange, repeat

# ==================== 1. 轻量级对称差分编码模块 ====================
class LightweightSymmetricEncoder(nn.Module):
    """
    轻量级NCCT对称差分编码器
    """
    def __init__(self, in_channels=1, feature_size=24):
        super(LightweightSymmetricEncoder, self).__init__()
        self.feature_size = feature_size
        
        # 简化的3D CNN
        self.conv3d = nn.Sequential(
            nn.Conv3d(in_channels, feature_size//4, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_size//4),
            nn.ReLU(inplace=True),
            nn.Conv3d(feature_size//4, feature_size//2, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_size//2),
            nn.ReLU(inplace=True),
            nn.Conv3d(feature_size//2, feature_size, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_size),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        B, C, D, H, W = x.shape
        
        # 简化的对称差分计算
        x_left = x[:, :, :, :, :W//2]
        x_right = x[:, :, :, :, W//2:]
        x_right_flipped = torch.flip(x_right, dims=[3])
        x_sym = torch.abs(x_left - x_right_flipped)
        
        # 通过3D CNN提取特征
        features = self.conv3d(x_sym)
        return features

# ==================== 2. 轻量级CTA编码器 ====================
class LightweightCTAEncoder(nn.Module):
    """
    轻量级CTA血管特征提取器
    """
    def __init__(self, feature_size=24):
        super(LightweightCTAEncoder, self).__init__()
        self.feature_size = feature_size
        
        # 简化的3D CNN
        self.conv3d = nn.Sequential(
            nn.Conv3d(1, feature_size//4, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_size//4),
            nn.ReLU(inplace=True),
            nn.Conv3d(feature_size//4, feature_size//2, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_size//2),
            nn.ReLU(inplace=True),
            nn.Conv3d(feature_size//2, feature_size, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_size),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        return self.conv3d(x)

# ==================== 3. 轻量级CTP编码器 ====================
class LightweightCTPEncoder(nn.Module):
    """
    轻量级CTP时空编码器
    """
    def __init__(self, in_channels=1, feature_size=24):
        super(LightweightCTPEncoder, self).__init__()
        self.feature_size = feature_size
        
        # 简化的3D CNN
        self.conv3d = nn.Sequential(
            nn.Conv3d(in_channels, feature_size//4, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_size//4),
            nn.ReLU(inplace=True),
            nn.Conv3d(feature_size//4, feature_size//2, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_size//2),
            nn.ReLU(inplace=True),
            nn.Conv3d(feature_size//2, feature_size, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_size),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        B, C, T, D, H, W = x.shape
        
        # 重塑为4D
        x_reshaped = x.view(B*T, C, D, H, W)
        
        # 3D CNN提取空间特征
        spatial_features = self.conv3d(x_reshaped)
        spatial_features = spatial_features.view(B, T, self.feature_size, D, H, W)
        
        # 简化的时序处理：取平均
        temporal_features = spatial_features.mean(dim=1)  # [B, feature_size, D, H, W]
        
        return temporal_features

# ==================== 4. 轻量级跨模态融合 ====================
class LightweightCrossModalFusion(nn.Module):
    """
    轻量级跨模态融合模块
    """
    def __init__(self, feature_size=24):
        super(LightweightCrossModalFusion, self).__init__()
        self.feature_size = feature_size
        
        # 简单的线性融合
        self.fusion = nn.Sequential(
            nn.Conv3d(feature_size * 3, feature_size, kernel_size=1),
            nn.BatchNorm3d(feature_size),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, ncct_feat, cta_feat, ctp_feat):
        # 拼接三个模态
        fused = torch.cat([ncct_feat, cta_feat, ctp_feat], dim=1)
        
        # 融合
        fused_features = self.fusion(fused)
        
        return fused_features

# ==================== 5. 轻量级多任务头 ====================
class LightweightMultiTaskHeads(nn.Module):
    """
    轻量级多任务预测头
    """
    def __init__(self, feature_size=24, num_classes=2):
        super(LightweightMultiTaskHeads, self).__init__()
        
        # 分割头
        self.segmentation_head = nn.Sequential(
            nn.Conv3d(feature_size, feature_size//2, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_size//2),
            nn.ReLU(inplace=True),
            nn.Conv3d(feature_size//2, num_classes, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 检测头
        self.detection_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(feature_size, 2),
            nn.Softmax(dim=1)
        )
        
        # 评分头
        self.scoring_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(feature_size, 1),
            nn.Sigmoid()
        )
        
    def forward(self, features):
        seg_output = self.segmentation_head(features)
        det_output = self.detection_head(features)
        score_output = self.scoring_head(features)
        
        return seg_output, det_output, score_output

# ==================== 6. 轻量级统一模型 ====================
class LightweightUnifiedModel(nn.Module):
    """
    轻量级统一多模态卒中分诊模型
    """
    def __init__(self, 
                 ncct_channels=1,
                 cta_channels=1, 
                 ctp_channels=1,
                 feature_size=24,
                 num_classes=2):
        super(LightweightUnifiedModel, self).__init__()
        
        self.feature_size = feature_size
        self.num_classes = num_classes
        
        # 模态编码器
        self.ncct_encoder = LightweightSymmetricEncoder(ncct_channels, feature_size)
        self.cta_encoder = LightweightCTAEncoder(feature_size)
        self.ctp_encoder = LightweightCTPEncoder(ctp_channels, feature_size)
        
        # 跨模态融合
        self.cross_modal_fusion = LightweightCrossModalFusion(feature_size)
        
        # 多任务头
        self.multi_task_heads = LightweightMultiTaskHeads(feature_size, num_classes)
        
    def forward(self, ncct_input, cta_input, ctp_input):
        # 模态特征编码
        ncct_features = self.ncct_encoder(ncct_input)
        cta_features = self.cta_encoder(cta_input)
        ctp_features = self.ctp_encoder(ctp_input)
        
        # 确保特征维度一致
        B, C, D, H, W = ncct_features.shape
        cta_features = F.interpolate(cta_features, size=(D, H, W), mode='trilinear', align_corners=False)
        ctp_features = F.interpolate(ctp_features, size=(D, H, W), mode='trilinear', align_corners=False)
        
        # 跨模态融合
        fused_features = self.cross_modal_fusion(ncct_features, cta_features, ctp_features)
        
        # 多任务预测
        seg_output, det_output, score_output = self.multi_task_heads(fused_features)
        
        return {
            'segmentation': seg_output,
            'detection': det_output,
            'scoring': score_output,
            'ncct_features': ncct_features,
            'cta_features': cta_features,
            'ctp_features': ctp_features,
            'fused_features': fused_features
        }
    
    def compute_loss(self, outputs, targets):
        """计算损失"""
        # 分割损失 - 处理维度不匹配
        seg_pred = outputs['segmentation']
        seg_target = targets['segmentation'].float()
        
        # 确保目标维度匹配预测维度
        if seg_target.dim() == 4:  # [B, D, H, W]
            seg_target = seg_target.unsqueeze(1)  # [B, 1, D, H, W]
        
        # 调整目标尺寸以匹配预测尺寸
        if seg_target.shape[2:] != seg_pred.shape[2:]:
            seg_target = F.interpolate(seg_target, size=seg_pred.shape[2:], mode='trilinear', align_corners=False)
        
        # 只使用第一个通道进行二分类
        seg_loss = F.binary_cross_entropy(seg_pred[:, 1:2], seg_target)
        
        # 检测损失 - 处理batch size不匹配
        det_pred = outputs['detection']
        det_target = targets['detection'].long()
        
        # 确保目标维度正确
        if det_target.dim() > 1:
            det_target = det_target.squeeze()
        
        det_loss = F.cross_entropy(det_pred, det_target)
        
        # 评分损失
        score_loss = F.mse_loss(outputs['scoring'], targets['scoring'].float())
        
        # 总损失
        total_loss = 2.0 * seg_loss + 1.0 * det_loss + 1.0 * score_loss
        
        return {
            'total_loss': total_loss,
            'seg_loss': seg_loss,
            'det_loss': det_loss,
            'score_loss': score_loss
        }

# ==================== 7. 轻量级推理器 ====================
class LightweightInference:
    """
    轻量级推理器
    """
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        self.model.eval()
        
    def predict(self, ncct_input, cta_input, ctp_input):
        with torch.no_grad():
            outputs = self.model(ncct_input, cta_input, ctp_input)
            
            seg_pred = torch.sigmoid(outputs['segmentation'])
            det_pred = torch.softmax(outputs['detection'], dim=1)
            score_pred = outputs['scoring']
            
            return {
                'segmentation': seg_pred,
                'detection': det_pred,
                'scoring': score_pred
            }
    
    def generate_report(self, predictions):
        lvo_prob = predictions['detection'][0, 1].item()
        lvo_detected = lvo_prob > 0.5
        collateral_score = predictions['scoring'][0, 0].item() * 3
        seg_mask = predictions['segmentation'][0, 1] > 0.5
        lesion_volume = seg_mask.sum().item()
        
        if lvo_detected and collateral_score < 1.0:
            risk_level = "HIGH_RISK"
        elif lvo_detected and collateral_score >= 1.0:
            risk_level = "MODERATE_RISK"
        else:
            risk_level = "LOW_RISK"
        
        return {
            'lvo_detected': lvo_detected,
            'lvo_probability': lvo_prob,
            'collateral_score': collateral_score,
            'lesion_volume': lesion_volume,
            'risk_level': risk_level
        }

# ==================== 8. 工具函数 ====================
def create_lightweight_model(config):
    """创建轻量级模型"""
    model = LightweightUnifiedModel(
        ncct_channels=config.get('ncct_channels', 1),
        cta_channels=config.get('cta_channels', 1),
        ctp_channels=config.get('ctp_channels', 1),
        feature_size=config.get('feature_size', 24),
        num_classes=config.get('num_classes', 2)
    )
    return model

if __name__ == "__main__":
    # 模型配置
    config = {
        'ncct_channels': 1,
        'cta_channels': 1,
        'ctp_channels': 1,
        'feature_size': 24,
        'num_classes': 2
    }
    
    # 创建模型
    model = create_lightweight_model(config)
    print(f"轻量级模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建推理器
    inference = LightweightInference(model)
    
    print("✅ 轻量级统一多模态卒中分诊模型创建成功！")
    print("🔹 核心创新：跨模态统一决策架构")
    print("🔹 三任务联合推理：检测+评分+分割")
    print("🔹 多模态融合：NCCT+CTA+CTP")
    print("🔹 轻量级设计：减少内存使用")
