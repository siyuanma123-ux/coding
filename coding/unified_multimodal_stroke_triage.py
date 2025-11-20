"""
Unified Multimodal Learning for Stroke Triage: Joint Detection, Scoring, and Segmentation
整合多模态CT影像的卒中分诊统一学习框架

核心创新：
1. 跨模态统一决策架构 - 融合NCCT/CTA/CTP三模态
2. 三任务联合推理 - 检测(LVO)/评分(侧支)/分割(梗死)
3. 对称差分编码 - NCCT半脑镜像差分
4. 血管图神经网络 - CTA拓扑特征提取
5. 时空卷积编码 - CTP血流动力学建模
6. 跨模态注意力融合 - 多模态信息交互
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import cv2
from scipy import ndimage
from scipy.ndimage import gaussian_filter
from scipy.ndimage.filters import gaussian_filter1d
import torchvision.transforms as transforms
from einops import rearrange, repeat

# ==================== 1. 对称差分编码模块 (NCCT分支) ====================
class SymmetricDifferenceEncoder(nn.Module):
    """
    NCCT对称差分编码器
    核心创新：半脑镜像差分 X_sym = |X_left - flip(X_right)|
    捕捉左右半球信号强度不对称性 - 早期缺血的重要线索
    """
    def __init__(self, in_channels=1, feature_size=48):
        super(SymmetricDifferenceEncoder, self).__init__()
        self.feature_size = feature_size
        
        # 对称差分计算
        self.symmetric_diff = nn.Conv3d(in_channels, in_channels, kernel_size=1, padding=0)
        
        # Swin-UNETR backbone (基于窗口注意力Transformer)
        from monai.networks.nets import SwinUNETR
        self.swin_unetr = SwinUNETR(
            in_channels=in_channels,
            out_channels=feature_size,
            feature_size=feature_size,
            use_checkpoint=True,
            spatial_dims=3
        )
        
    def forward(self, x):
        """
        Args:
            x: NCCT影像 [B, C, D, H, W]
        Returns:
            features: 对称差分特征 [B, feature_size, D, H, W]
        """
        B, C, D, H, W = x.shape
        
        # 计算半脑镜像差分
        x_left = x[:, :, :, :, :W//2]  # 左半球
        x_right = x[:, :, :, :, W//2:]  # 右半球
        x_right_flipped = torch.flip(x_right, dims=[3])  # 水平翻转右半球
        
        # 对称差分: |X_left - flip(X_right)|
        x_sym = torch.abs(x_left - x_right_flipped)
        
        # 通过Swin-UNETR提取特征
        features = self.swin_unetr(x_sym)
        
        return features

# ==================== 2. 血管图神经网络 (CTA分支) ====================
class VesselGraphAttentionLayer(nn.Module):
    """
    血管图注意力层 - 基于GAT的血管拓扑特征聚合
    """
    def __init__(self, in_features, out_features, dropout=0.1, alpha=0.2):
        super(VesselGraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        
        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, h, adj):
        """
        Args:
            h: 节点特征 [N, in_features]
            adj: 邻接矩阵 [N, N]
        Returns:
            h_prime: 聚合后特征 [N, out_features]
        """
        Wh = torch.mm(h, self.W)  # [N, out_features]
        e = self._prepare_attentional_mechanism_input(Wh)
        
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = self.dropout(attention)
        
        h_prime = torch.matmul(attention, Wh)
        return F.elu(h_prime)
    
    def _prepare_attentional_mechanism_input(self, Wh):
        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])
        Wh2 = torch.matmul(Wh, self.a[self.out_features:, :])
        e = Wh1 + Wh2.T
        return self.leakyrelu(e)

class VesselGraphNeuralNetwork(nn.Module):
    """
    CTA血管图神经网络
    核心创新：Frangi滤波 + GAT聚合血管拓扑信息
    定量刻画侧支循环情况
    """
    def __init__(self, nfeat, nhid, nclass, dropout=0.1, alpha=0.2, nheads=4):
        super(VesselGraphNeuralNetwork, self).__init__()
        self.dropout = dropout
        
        # 多头图注意力层
        self.attentions = [VesselGraphAttentionLayer(nfeat, nhid, dropout, alpha) 
                          for _ in range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)
        
        self.out_att = VesselGraphAttentionLayer(nhid * nheads, nclass, dropout, alpha)
        
    def forward(self, x, adj):
        """
        Args:
            x: 节点特征 [N, nfeat]
            adj: 邻接矩阵 [N, N]
        Returns:
            output: 血管拓扑特征 [N, nclass]
        """
        x = F.dropout(x, self.dropout, training=self.training)
        x = torch.cat([att(x, adj) for att in self.attentions], dim=1)
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.elu(self.out_att(x, adj))
        return F.log_softmax(x, dim=1)

class CTAVesselExtractor(nn.Module):
    """
    CTA血管特征提取器
    1. Frangi滤波提取血管结构
    2. 中心线提取构造血管图
    3. GAT聚合拓扑信息
    """
    def __init__(self, feature_size=48):
        super(CTAVesselExtractor, self).__init__()
        self.feature_size = feature_size
        
        # Frangi滤波参数
        self.frangi_sigma = [1.0, 2.0, 3.0]
        
        # 血管图神经网络
        self.gat = VesselGraphNeuralNetwork(
            nfeat=feature_size,
            nhid=feature_size//2,
            nclass=feature_size,
            dropout=0.1,
            alpha=0.2,
            nheads=4
        )
        
        # 3D卷积特征提取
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
        
    def frangi_filter(self, image, sigma_range=(1, 3), sigma_step=1):
        """
        Frangi血管滤波
        """
        # 简化的Frangi滤波实现
        filtered = gaussian_filter(image, sigma=sigma_range[0])
        return filtered
    
    def extract_vessel_centerlines(self, vessel_image):
        """
        提取血管中心线
        """
        # 简化的中心线提取
        centerlines = ndimage.binary_erosion(vessel_image)
        return centerlines
    
    def construct_vessel_graph(self, centerlines):
        """
        构造血管图：节点为分叉点，边为血管段
        """
        # 简化的图构造
        nodes = np.where(centerlines > 0)
        n_nodes = len(nodes[0])
        
        # 构造邻接矩阵
        adj_matrix = np.zeros((n_nodes, n_nodes))
        # 这里应该实现更复杂的图构造逻辑
        
        return nodes, adj_matrix
    
    def forward(self, x):
        """
        Args:
            x: CTA影像 [B, C, D, H, W]
        Returns:
            vessel_features: 血管拓扑特征 [B, feature_size, D, H, W]
        """
        B, C, D, H, W = x.shape
        
        # 1. Frangi滤波提取血管结构
        vessel_enhanced = []
        for b in range(B):
            vessel_img = self.frangi_filter(x[b, 0].cpu().numpy())
            vessel_enhanced.append(torch.from_numpy(vessel_img).unsqueeze(0))
        vessel_enhanced = torch.stack(vessel_enhanced).to(x.device)
        
        # 2. 3D卷积特征提取
        conv_features = self.conv3d(vessel_enhanced)
        
        # 3. 中心线提取和图构造
        vessel_features = conv_features  # 简化实现
        
        return vessel_features

# ==================== 3. 时空卷积编码器 (CTP分支) ====================
class TemporalConvolution3D(nn.Module):
    """
    3D时空卷积编码器
    核心创新：3D-UNETR + 1D时序卷积
    精确恢复血流动力学变化
    """
    def __init__(self, in_channels=1, feature_size=48):
        super(TemporalConvolution3D, self).__init__()
        self.feature_size = feature_size
        
        # 3D-UNETR backbone
        from monai.networks.nets import UNETR
        self.unetr = UNETR(
            in_channels=in_channels,
            out_channels=feature_size,
            feature_size=feature_size,
            spatial_dims=3
        )
        
        # 时序卷积层
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(feature_size, feature_size//2, kernel_size=3, padding=1),
            nn.BatchNorm1d(feature_size//2),
            nn.ReLU(inplace=True),
            nn.Conv1d(feature_size//2, feature_size, kernel_size=3, padding=1),
            nn.BatchNorm1d(feature_size),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        """
        Args:
            x: CTP时序影像 [B, C, T, D, H, W]
        Returns:
            temporal_features: 时空特征 [B, feature_size, T, D, H, W]
        """
        B, C, T, D, H, W = x.shape
        
        # 重塑为4D用于UNETR处理
        x_reshaped = x.view(B*T, C, D, H, W)
        
        # 3D-UNETR提取空间特征
        spatial_features = self.unetr(x_reshaped)  # [B*T, feature_size, D, H, W]
        spatial_features = spatial_features.view(B, T, self.feature_size, D, H, W)
        
        # 时序维度卷积
        temporal_features = []
        for t in range(T):
            # 对每个时间点应用时序卷积
            temp_feat = spatial_features[:, t]  # [B, feature_size, D, H, W]
            temp_feat_flat = temp_feat.view(B, self.feature_size, -1)  # [B, feature_size, D*H*W]
            
            # 1D时序卷积
            temp_conv = self.temporal_conv(temp_feat_flat)  # [B, feature_size, D*H*W]
            temp_conv = temp_conv.view(B, self.feature_size, D, H, W)
            
            temporal_features.append(temp_conv)
        
        temporal_features = torch.stack(temporal_features, dim=2)  # [B, feature_size, T, D, H, W]
        
        return temporal_features

# ==================== 4. 跨模态注意力融合模块 ====================
class CrossModalAttention(nn.Module):
    """
    跨模态注意力融合模块
    核心创新：Query-Key交互融合，自动权衡多模态贡献
    """
    def __init__(self, feature_size=48, num_heads=8):
        super(CrossModalAttention, self).__init__()
        self.feature_size = feature_size
        self.num_heads = num_heads
        self.head_dim = feature_size // num_heads
        
        # 线性变换层
        self.query_proj = nn.Linear(feature_size, feature_size)
        self.key_proj = nn.Linear(feature_size, feature_size)
        self.value_proj = nn.Linear(feature_size, feature_size)
        self.out_proj = nn.Linear(feature_size, feature_size)
        
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, ncct_feat, cta_feat, ctp_feat):
        """
        Args:
            ncct_feat: NCCT特征 [B, feature_size, D, H, W]
            cta_feat: CTA特征 [B, feature_size, D, H, W]
            ctp_feat: CTP特征 [B, feature_size, T, D, H, W]
        Returns:
            fused_features: 融合特征 [B, feature_size, D, H, W]
        """
        B, C, D, H, W = ncct_feat.shape
        
        # 重塑为序列格式
        ncct_seq = ncct_feat.view(B, C, -1).transpose(1, 2)  # [B, D*H*W, C]
        cta_seq = cta_feat.view(B, C, -1).transpose(1, 2)   # [B, D*H*W, C]
        
        # CTP特征取平均时间维度
        ctp_seq = ctp_feat.mean(dim=2).view(B, C, -1).transpose(1, 2)  # [B, D*H*W, C]
        
        # 拼接三个模态
        combined_seq = torch.cat([ncct_seq, cta_seq, ctp_seq], dim=1)  # [B, 3*D*H*W, C]
        
        # 多头注意力
        Q = self.query_proj(combined_seq)  # [B, 3*D*H*W, C]
        K = self.key_proj(combined_seq)
        V = self.value_proj(combined_seq)
        
        # 重塑为多头格式
        Q = Q.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 计算注意力权重
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 应用注意力
        attended = torch.matmul(attn_weights, V)
        attended = attended.transpose(1, 2).contiguous().view(B, -1, C)
        
        # 输出投影
        output = self.out_proj(attended)
        
        # 重塑回空间格式
        fused_features = output[:, :D*H*W, :].transpose(1, 2).view(B, C, D, H, W)
        
        return fused_features

# ==================== 5. 多任务共享解码器 ====================
class MultiTaskSharedDecoder(nn.Module):
    """
    多任务共享解码器
    核心创新：U-Net结构上采样解码，权重在多任务间共享
    """
    def __init__(self, feature_size=48, num_classes=2):
        super(MultiTaskSharedDecoder, self).__init__()
        self.feature_size = feature_size
        self.num_classes = num_classes
        
        # 上采样层
        self.upconv1 = nn.ConvTranspose3d(feature_size, feature_size//2, kernel_size=2, stride=2)
        self.upconv2 = nn.ConvTranspose3d(feature_size//2, feature_size//4, kernel_size=2, stride=2)
        self.upconv3 = nn.ConvTranspose3d(feature_size//4, feature_size//8, kernel_size=2, stride=2)
        
        # 特征融合层
        self.fusion1 = nn.Conv3d(feature_size + feature_size//2, feature_size//2, kernel_size=3, padding=1)
        self.fusion2 = nn.Conv3d(feature_size//2 + feature_size//4, feature_size//4, kernel_size=3, padding=1)
        self.fusion3 = nn.Conv3d(feature_size//4 + feature_size//8, feature_size//8, kernel_size=3, padding=1)
        
        # 最终输出层
        self.final_conv = nn.Conv3d(feature_size//8, num_classes, kernel_size=1)
        
    def forward(self, x):
        """
        Args:
            x: 融合特征 [B, feature_size, D, H, W]
        Returns:
            shared_features: 共享特征 [B, feature_size//8, D, H, W]
        """
        # 上采样和特征融合
        x1 = self.upconv1(x)
        x1 = F.relu(x1)
        
        x2 = self.upconv2(x1)
        x2 = F.relu(x2)
        
        x3 = self.upconv3(x2)
        x3 = F.relu(x3)
        
        # 最终输出
        shared_features = self.final_conv(x3)
        
        return shared_features

# ==================== 6. 多任务预测头 ====================
class MultiTaskHeads(nn.Module):
    """
    多任务预测头
    1. 分割头：梗死区域分割
    2. 检测头：LVO检测
    3. 评分头：侧支循环评分
    """
    def __init__(self, feature_size=48, num_classes=2):
        super(MultiTaskHeads, self).__init__()
        
        # 分割头：3D卷积 + Sigmoid
        self.segmentation_head = nn.Sequential(
            nn.Conv3d(feature_size, feature_size//2, kernel_size=3, padding=1),
            nn.BatchNorm3d(feature_size//2),
            nn.ReLU(inplace=True),
            nn.Conv3d(feature_size//2, num_classes, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 检测头：全局平均池化 + FC层 + Softmax
        self.detection_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(feature_size, feature_size//2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(feature_size//2, 2),  # LVO有无
            nn.Softmax(dim=1)
        )
        
        # 评分头：全局平均池化 + FC层 + Sigmoid
        self.scoring_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(feature_size, feature_size//2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(feature_size//2, 1),  # 侧支评分(0-3)
            nn.Sigmoid()
        )
        
    def forward(self, shared_features):
        """
        Args:
            shared_features: 共享特征 [B, feature_size, D, H, W]
        Returns:
            seg_output: 分割输出 [B, num_classes, D, H, W]
            det_output: 检测输出 [B, 2]
            score_output: 评分输出 [B, 1]
        """
        # 分割预测
        seg_output = self.segmentation_head(shared_features)
        
        # 检测预测
        det_output = self.detection_head(shared_features)
        
        # 评分预测
        score_output = self.scoring_head(shared_features)
        
        return seg_output, det_output, score_output

# ==================== 7. 跨模态一致性正则化 ====================
class CrossModalConsistencyLoss(nn.Module):
    """
    跨模态一致性损失
    约束不同模态预测的一致性
    """
    def __init__(self, weight=1.0):
        super(CrossModalConsistencyLoss, self).__init__()
        self.weight = weight
        
    def forward(self, ncct_pred, cta_pred, ctp_pred):
        """
        Args:
            ncct_pred: NCCT预测 [B, C, D, H, W]
            cta_pred: CTA预测 [B, C, D, H, W]
            ctp_pred: CTP预测 [B, C, D, H, W]
        Returns:
            consistency_loss: 一致性损失
        """
        # L2一致性损失
        loss_ncct_cta = F.mse_loss(ncct_pred, cta_pred)
        loss_cta_ctp = F.mse_loss(cta_pred, ctp_pred)
        loss_ncct_ctp = F.mse_loss(ncct_pred, ctp_pred)
        
        consistency_loss = (loss_ncct_cta + loss_cta_ctp + loss_ncct_ctp) / 3.0
        
        return self.weight * consistency_loss

# ==================== 8. 统一多模态学习主模型 ====================
class UnifiedMultimodalStrokeTriage(nn.Module):
    """
    统一多模态卒中分诊模型
    核心架构：跨模态统一决策架构
    """
    def __init__(self, 
                 ncct_channels=1,
                 cta_channels=1, 
                 ctp_channels=1,
                 feature_size=48,
                 num_classes=2,
                 dropout_rate=0.1):
        super(UnifiedMultimodalStrokeTriage, self).__init__()
        
        self.feature_size = feature_size
        self.num_classes = num_classes
        
        # 1. 模态特征编码器
        self.ncct_encoder = SymmetricDifferenceEncoder(ncct_channels, feature_size)
        self.cta_encoder = CTAVesselExtractor(feature_size)
        self.ctp_encoder = TemporalConvolution3D(ctp_channels, feature_size)
        
        # 2. 跨模态注意力融合
        self.cross_modal_attention = CrossModalAttention(feature_size)
        
        # 3. 多任务共享解码器
        self.shared_decoder = MultiTaskSharedDecoder(feature_size, num_classes)
        
        # 4. 多任务预测头
        self.multi_task_heads = MultiTaskHeads(feature_size, num_classes)
        
        # 5. 一致性正则化
        self.consistency_loss = CrossModalConsistencyLoss(weight=1.0)
        
        # 6. 损失函数权重
        self.lambda_seg = 2.0
        self.lambda_det = 1.0
        self.lambda_score = 1.0
        
    def forward(self, ncct_input, cta_input, ctp_input):
        """
        Args:
            ncct_input: NCCT影像 [B, 1, D, H, W]
            cta_input: CTA影像 [B, 1, D, H, W]
            ctp_input: CTP影像 [B, 1, T, D, H, W]
        Returns:
            outputs: 多任务输出字典
        """
        # 1. 模态特征编码
        ncct_features = self.ncct_encoder(ncct_input)
        cta_features = self.cta_encoder(cta_input)
        ctp_features = self.ctp_encoder(ctp_input)
        
        # 2. 跨模态注意力融合
        fused_features = self.cross_modal_attention(ncct_features, cta_features, ctp_features)
        
        # 3. 多任务共享解码
        shared_features = self.shared_decoder(fused_features)
        
        # 4. 多任务预测
        seg_output, det_output, score_output = self.multi_task_heads(shared_features)
        
        # 5. 构建输出字典
        outputs = {
            'segmentation': seg_output,      # 梗死区域分割
            'detection': det_output,         # LVO检测
            'scoring': score_output,        # 侧支循环评分
            'ncct_features': ncct_features, # NCCT特征
            'cta_features': cta_features,    # CTA特征
            'ctp_features': ctp_features,    # CTP特征
            'fused_features': fused_features # 融合特征
        }
        
        return outputs
    
    def compute_loss(self, outputs, targets):
        """
        计算多任务联合损失
        """
        # 分割损失 (Dice + BCE)
        seg_loss = self._compute_segmentation_loss(outputs['segmentation'], targets['segmentation'])
        
        # 检测损失 (CrossEntropy)
        det_loss = self._compute_detection_loss(outputs['detection'], targets['detection'])
        
        # 评分损失 (MSE)
        score_loss = self._compute_scoring_loss(outputs['scoring'], targets['scoring'])
        
        # 一致性损失
        consistency_loss = self.consistency_loss(
            outputs['ncct_features'], 
            outputs['cta_features'], 
            outputs['ctp_features']
        )
        
        # 联合损失
        total_loss = (self.lambda_seg * seg_loss + 
                     self.lambda_det * det_loss + 
                     self.lambda_score * score_loss + 
                     consistency_loss)
        
        return {
            'total_loss': total_loss,
            'seg_loss': seg_loss,
            'det_loss': det_loss,
            'score_loss': score_loss,
            'consistency_loss': consistency_loss
        }
    
    def _compute_segmentation_loss(self, pred, target):
        """分割损失：Dice + BCE"""
        # Dice损失
        dice_loss = self._dice_loss(pred, target)
        
        # BCE损失
        bce_loss = F.binary_cross_entropy(pred, target.float())
        
        return dice_loss + bce_loss
    
    def _compute_detection_loss(self, pred, target):
        """检测损失：CrossEntropy"""
        return F.cross_entropy(pred, target.long())
    
    def _compute_scoring_loss(self, pred, target):
        """评分损失：MSE"""
        return F.mse_loss(pred, target.float())
    
    def _dice_loss(self, pred, target, smooth=1e-6):
        """Dice损失计算"""
        pred = torch.sigmoid(pred)
        target = target.float()
        
        intersection = (pred * target).sum(dim=(2, 3, 4))
        union = pred.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))
        
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return 1.0 - dice.mean()

# ==================== 9. 推理和报告生成 ====================
class StrokeTriageInference:
    """
    卒中分诊推理和报告生成
    """
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.eval()
        
    def predict(self, ncct_input, cta_input, ctp_input):
        """
        推理预测
        """
        with torch.no_grad():
            outputs = self.model(ncct_input, cta_input, ctp_input)
            
            # 后处理
            seg_pred = torch.sigmoid(outputs['segmentation'])
            det_pred = torch.softmax(outputs['detection'], dim=1)
            score_pred = outputs['scoring']
            
            return {
                'segmentation': seg_pred,
                'detection': det_pred,
                'scoring': score_pred
            }
    
    def generate_report(self, predictions):
        """
        生成自动化分诊报告
        """
        # LVO检测结果
        lvo_prob = predictions['detection'][0, 1].item()
        lvo_detected = lvo_prob > 0.5
        
        # 侧支循环评分
        collateral_score = predictions['scoring'][0, 0].item() * 3  # 0-3分
        
        # 梗死体积计算
        seg_mask = predictions['segmentation'][0, 1] > 0.5
        lesion_volume = seg_mask.sum().item()
        
        # 生成报告
        report = {
            'lvo_detected': lvo_detected,
            'lvo_probability': lvo_prob,
            'collateral_score': collateral_score,
            'lesion_volume': lesion_volume,
            'risk_level': self._assess_risk_level(lvo_detected, collateral_score, lesion_volume)
        }
        
        return report
    
    def _assess_risk_level(self, lvo_detected, collateral_score, lesion_volume):
        """风险评估"""
        if lvo_detected and collateral_score < 1.0:
            return "HIGH_RISK"
        elif lvo_detected and collateral_score >= 1.0:
            return "MODERATE_RISK"
        else:
            return "LOW_RISK"

# ==================== 10. 训练配置和工具函数 ====================
def create_model(config):
    """创建模型实例"""
    model = UnifiedMultimodalStrokeTriage(
        ncct_channels=config.get('ncct_channels', 1),
        cta_channels=config.get('cta_channels', 1),
        ctp_channels=config.get('ctp_channels', 1),
        feature_size=config.get('feature_size', 48),
        num_classes=config.get('num_classes', 2),
        dropout_rate=config.get('dropout_rate', 0.1)
    )
    return model

def get_optimizer(model, config):
    """获取优化器"""
    if config.get('optimizer', 'adamw') == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 1e-5)
        )
    elif config.get('optimizer') == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 1e-5)
        )
    else:
        raise ValueError(f"Unsupported optimizer: {config.get('optimizer')}")
    
    return optimizer

def get_scheduler(optimizer, config):
    """获取学习率调度器"""
    if config.get('scheduler') == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.get('max_epochs', 300)
        )
    elif config.get('scheduler') == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.get('step_size', 100), gamma=0.1
        )
    else:
        scheduler = None
    
    return scheduler

# ==================== 11. 示例使用 ====================
if __name__ == "__main__":
    # 模型配置
    config = {
        'ncct_channels': 1,
        'cta_channels': 1,
        'ctp_channels': 1,
        'feature_size': 48,
        'num_classes': 2,
        'dropout_rate': 0.1,
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'optimizer': 'adamw',
        'scheduler': 'cosine',
        'max_epochs': 300
    }
    
    # 创建模型
    model = create_model(config)
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建优化器和调度器
    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)
    
    # 创建推理器
    inference = StrokeTriageInference(model)
    
    print("✅ 统一多模态卒中分诊模型创建成功！")
    print("🔹 核心创新：跨模态统一决策架构")
    print("🔹 三任务联合推理：检测+评分+分割")
    print("🔹 多模态融合：NCCT+CTA+CTP")
