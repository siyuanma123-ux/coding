"""
统一多模态卒中分诊模型训练脚本
整合PerfU-Net、SwinUNETR、nnU-Net、GAT等模型组件
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
import wandb
from tqdm import tqdm
import logging
from pathlib import Path

# 导入统一模型
from unified_multimodal_stroke_triage import (
    UnifiedMultimodalStrokeTriage,
    StrokeTriageInference,
    create_model,
    get_optimizer,
    get_scheduler
)

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StrokeTriageDataset(Dataset):
    """
    卒中分诊数据集
    支持NCCT、CTA、CTP三模态数据
    """
    def __init__(self, data_dir, split='train', transform=None):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        
        # 加载数据列表
        self.data_list = self._load_data_list()
        
    def _load_data_list(self):
        """加载数据列表"""
        json_file = self.data_dir / f"{self.split}.json"
        if json_file.exists():
            with open(json_file, 'r') as f:
                return json.load(f)
        else:
            # 如果没有JSON文件，扫描目录
            data_list = []
            for case_dir in self.data_dir.glob("*"):
                if case_dir.is_dir():
                    ncct_file = case_dir / "ncct.nii.gz"
                    cta_file = case_dir / "cta.nii.gz"
                    ctp_file = case_dir / "ctp.nii.gz"
                    
                    if all(f.exists() for f in [ncct_file, cta_file, ctp_file]):
                        data_list.append({
                            'case_id': case_dir.name,
                            'ncct': str(ncct_file),
                            'cta': str(cta_file),
                            'ctp': str(ctp_file),
                            'segmentation': str(case_dir / "segmentation.nii.gz"),
                            'lvo_label': int(case_dir / "lvo_label.txt").read_text().strip() if (case_dir / "lvo_label.txt").exists() else 0,
                            'collateral_score': float((case_dir / "collateral_score.txt").read_text().strip()) if (case_dir / "collateral_score.txt").exists() else 0.0
                        })
            return data_list
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        case_data = self.data_list[idx]
        
        # 加载NCCT数据
        ncct = self._load_nifti(case_data['ncct'])
        
        # 加载CTA数据
        cta = self._load_nifti(case_data['cta'])
        
        # 加载CTP数据（时序）
        ctp = self._load_nifti(case_data['ctp'])
        
        # 加载分割标签
        segmentation = self._load_nifti(case_data['segmentation'])
        
        # 标签
        lvo_label = case_data['lvo_label']
        collateral_score = case_data['collateral_score']
        
        # 数据预处理
        if self.transform:
            ncct, cta, ctp, segmentation = self.transform(ncct, cta, ctp, segmentation)
        
        return {
            'ncct': torch.FloatTensor(ncct),
            'cta': torch.FloatTensor(cta),
            'ctp': torch.FloatTensor(ctp),
            'segmentation': torch.LongTensor(segmentation),
            'lvo_label': torch.LongTensor([lvo_label]),
            'collateral_score': torch.FloatTensor([collateral_score]),
            'case_id': case_data['case_id']
        }
    
    def _load_nifti(self, file_path):
        """加载NIfTI文件"""
        try:
            import nibabel as nib
            img = nib.load(file_path)
            return img.get_fdata()
        except ImportError:
            # 如果没有nibabel，返回随机数据用于测试
            logger.warning("nibabel not available, using random data")
            return np.random.rand(96, 96, 96)

class StrokeTriageTrainer:
    """
    卒中分诊模型训练器
    """
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建模型
        self.model = create_model(config).to(self.device)
        
        # 创建优化器和调度器
        self.optimizer = get_optimizer(self.model, config)
        self.scheduler = get_scheduler(self.optimizer, config)
        
        # 创建数据集
        self.train_dataset = StrokeTriageDataset(
            config['data_dir'], split='train'
        )
        self.val_dataset = StrokeTriageDataset(
            config['data_dir'], split='val'
        )
        
        # 创建数据加载器
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config.get('batch_size', 2),
            shuffle=True,
            num_workers=config.get('num_workers', 4),
            pin_memory=True
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config.get('batch_size', 2),
            shuffle=False,
            num_workers=config.get('num_workers', 4),
            pin_memory=True
        )
        
        # 创建推理器
        self.inference = StrokeTriageInference(self.model, self.device)
        
        # 创建日志记录器
        self.writer = SummaryWriter(config.get('log_dir', 'logs'))
        
        # 训练状态
        self.current_epoch = 0
        self.best_dice = 0.0
        
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        seg_loss = 0.0
        det_loss = 0.0
        score_loss = 0.0
        consistency_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        for batch_idx, batch in enumerate(pbar):
            # 数据移动到设备
            ncct = batch['ncct'].to(self.device)
            cta = batch['cta'].to(self.device)
            ctp = batch['ctp'].to(self.device)
            segmentation = batch['segmentation'].to(self.device)
            lvo_label = batch['lvo_label'].to(self.device)
            collateral_score = batch['collateral_score'].to(self.device)
            
            # 前向传播
            outputs = self.model(ncct, cta, ctp)
            
            # 计算损失
            targets = {
                'segmentation': segmentation,
                'detection': lvo_label,
                'scoring': collateral_score
            }
            
            losses = self.model.compute_loss(outputs, targets)
            
            # 反向传播
            self.optimizer.zero_grad()
            losses['total_loss'].backward()
            self.optimizer.step()
            
            # 累计损失
            total_loss += losses['total_loss'].item()
            seg_loss += losses['seg_loss'].item()
            det_loss += losses['det_loss'].item()
            score_loss += losses['score_loss'].item()
            consistency_loss += losses['consistency_loss'].item()
            
            # 更新进度条
            pbar.set_postfix({
                'Loss': f"{losses['total_loss'].item():.4f}",
                'Seg': f"{losses['seg_loss'].item():.4f}",
                'Det': f"{losses['det_loss'].item():.4f}",
                'Score': f"{losses['score_loss'].item():.4f}"
            })
        
        # 计算平均损失
        avg_losses = {
            'total_loss': total_loss / len(self.train_loader),
            'seg_loss': seg_loss / len(self.train_loader),
            'det_loss': det_loss / len(self.train_loader),
            'score_loss': score_loss / len(self.train_loader),
            'consistency_loss': consistency_loss / len(self.train_loader)
        }
        
        return avg_losses
    
    def validate_epoch(self):
        """验证一个epoch"""
        self.model.eval()
        total_loss = 0.0
        seg_loss = 0.0
        det_loss = 0.0
        score_loss = 0.0
        
        # 评估指标
        dice_scores = []
        lvo_accuracies = []
        score_maes = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            for batch_idx, batch in enumerate(pbar):
                # 数据移动到设备
                ncct = batch['ncct'].to(self.device)
                cta = batch['cta'].to(self.device)
                ctp = batch['ctp'].to(self.device)
                segmentation = batch['segmentation'].to(self.device)
                lvo_label = batch['lvo_label'].to(self.device)
                collateral_score = batch['collateral_score'].to(self.device)
                
                # 前向传播
                outputs = self.model(ncct, cta, ctp)
                
                # 计算损失
                targets = {
                    'segmentation': segmentation,
                    'detection': lvo_label,
                    'scoring': collateral_score
                }
                
                losses = self.model.compute_loss(outputs, targets)
                
                # 累计损失
                total_loss += losses['total_loss'].item()
                seg_loss += losses['seg_loss'].item()
                det_loss += losses['det_loss'].item()
                score_loss += losses['score_loss'].item()
                
                # 计算评估指标
                # Dice分数
                seg_pred = torch.sigmoid(outputs['segmentation'])
                seg_pred_binary = (seg_pred > 0.5).float()
                dice = self._compute_dice(seg_pred_binary, segmentation.float())
                dice_scores.append(dice.item())
                
                # LVO检测准确率
                det_pred = torch.softmax(outputs['detection'], dim=1)
                det_pred_class = torch.argmax(det_pred, dim=1)
                lvo_acc = (det_pred_class == lvo_label.squeeze()).float().mean()
                lvo_accuracies.append(lvo_acc.item())
                
                # 侧支评分MAE
                score_pred = outputs['scoring']
                score_mae = torch.abs(score_pred - collateral_score).mean()
                score_maes.append(score_mae.item())
                
                # 更新进度条
                pbar.set_postfix({
                    'Dice': f"{dice.item():.4f}",
                    'LVO_Acc': f"{lvo_acc.item():.4f}",
                    'Score_MAE': f"{score_mae.item():.4f}"
                })
        
        # 计算平均指标
        avg_metrics = {
            'total_loss': total_loss / len(self.val_loader),
            'seg_loss': seg_loss / len(self.val_loader),
            'det_loss': det_loss / len(self.val_loader),
            'score_loss': score_loss / len(self.val_loader),
            'dice_score': np.mean(dice_scores),
            'lvo_accuracy': np.mean(lvo_accuracies),
            'score_mae': np.mean(score_maes)
        }
        
        return avg_metrics
    
    def _compute_dice(self, pred, target, smooth=1e-6):
        """计算Dice分数"""
        intersection = (pred * target).sum(dim=(2, 3, 4))
        union = pred.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return dice.mean()
    
    def train(self):
        """主训练循环"""
        logger.info("开始训练统一多模态卒中分诊模型...")
        
        for epoch in range(self.config.get('max_epochs', 300)):
            self.current_epoch = epoch
            
            # 训练
            train_metrics = self.train_epoch()
            
            # 验证
            val_metrics = self.validate_epoch()
            
            # 学习率调度
            if self.scheduler:
                self.scheduler.step()
            
            # 记录日志
            self._log_metrics(train_metrics, val_metrics)
            
            # 保存最佳模型
            if val_metrics['dice_score'] > self.best_dice:
                self.best_dice = val_metrics['dice_score']
                self._save_checkpoint(is_best=True)
                logger.info(f"新的最佳Dice分数: {self.best_dice:.4f}")
            
            # 定期保存检查点
            if epoch % self.config.get('save_interval', 10) == 0:
                self._save_checkpoint(is_best=False)
            
            logger.info(f"Epoch {epoch}: Train Loss={train_metrics['total_loss']:.4f}, "
                       f"Val Dice={val_metrics['dice_score']:.4f}, "
                       f"LVO Acc={val_metrics['lvo_accuracy']:.4f}")
        
        logger.info("训练完成！")
    
    def _log_metrics(self, train_metrics, val_metrics):
        """记录指标到TensorBoard和WandB"""
        # TensorBoard
        self.writer.add_scalar('Train/TotalLoss', train_metrics['total_loss'], self.current_epoch)
        self.writer.add_scalar('Train/SegLoss', train_metrics['seg_loss'], self.current_epoch)
        self.writer.add_scalar('Train/DetLoss', train_metrics['det_loss'], self.current_epoch)
        self.writer.add_scalar('Train/ScoreLoss', train_metrics['score_loss'], self.current_epoch)
        
        self.writer.add_scalar('Val/TotalLoss', val_metrics['total_loss'], self.current_epoch)
        self.writer.add_scalar('Val/SegLoss', val_metrics['seg_loss'], self.current_epoch)
        self.writer.add_scalar('Val/DetLoss', val_metrics['det_loss'], self.current_epoch)
        self.writer.add_scalar('Val/ScoreLoss', val_metrics['score_loss'], self.current_epoch)
        self.writer.add_scalar('Val/DiceScore', val_metrics['dice_score'], self.current_epoch)
        self.writer.add_scalar('Val/LVOAccuracy', val_metrics['lvo_accuracy'], self.current_epoch)
        self.writer.add_scalar('Val/ScoreMAE', val_metrics['score_mae'], self.current_epoch)
        
        # WandB
        if wandb.run is not None:
            wandb.log({
                'epoch': self.current_epoch,
                'train_loss': train_metrics['total_loss'],
                'val_dice': val_metrics['dice_score'],
                'val_lvo_acc': val_metrics['lvo_accuracy'],
                'val_score_mae': val_metrics['score_mae']
            })
    
    def _save_checkpoint(self, is_best=False):
        """保存检查点"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_dice': self.best_dice,
            'config': self.config
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # 保存检查点
        checkpoint_path = os.path.join(self.config.get('checkpoint_dir', 'checkpoints'), 
                                     f'checkpoint_epoch_{self.current_epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = os.path.join(self.config.get('checkpoint_dir', 'checkpoints'), 
                                   'best_model.pth')
            torch.save(checkpoint, best_path)
            logger.info(f"保存最佳模型到: {best_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_dice = checkpoint['best_dice']
        
        logger.info(f"加载检查点: {checkpoint_path}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='统一多模态卒中分诊模型训练')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--data_dir', type=str, required=True, help='数据目录')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='检查点目录')
    parser.add_argument('--log_dir', type=str, default='logs', help='日志目录')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点路径')
    parser.add_argument('--use_wandb', action='store_true', help='使用WandB记录')
    
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    # 更新配置
    config.update({
        'data_dir': args.data_dir,
        'checkpoint_dir': args.checkpoint_dir,
        'log_dir': args.log_dir
    })
    
    # 创建目录
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # 初始化WandB
    if args.use_wandb:
        wandb.init(
            project="unified-multimodal-stroke-triage",
            config=config,
            name=f"unified_model_{int(time.time())}"
        )
    
    # 创建训练器
    trainer = StrokeTriageTrainer(config)
    
    # 恢复训练
    if args.resume:
        trainer.load_checkpoint(args.resume)
        logger.info(f"从检查点恢复训练: {args.resume}")
    
    # 开始训练
    trainer.train()
    
    # 关闭WandB
    if args.use_wandb:
        wandb.finish()

if __name__ == "__main__":
    main()
