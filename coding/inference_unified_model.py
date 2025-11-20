"""
统一多模态卒中分诊模型推理脚本
支持单例推理和批量推理
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import nibabel as nib
from tqdm import tqdm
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

class StrokeTriageInferenceEngine:
    """
    卒中分诊推理引擎
    """
    def __init__(self, model_path, config_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 加载配置
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # 创建模型
        self.model = create_model(self.config['model'])
        self.model.to(self.device)
        
        # 加载模型权重
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
        
        # 创建推理器
        self.inference = StrokeTriageInference(self.model, self.device)
        
        logger.info(f"模型加载完成，设备: {self.device}")
    
    def preprocess_ncct(self, ncct_path):
        """预处理NCCT数据"""
        try:
            # 加载NIfTI文件
            img = nib.load(ncct_path)
            data = img.get_fdata()
            
            # 归一化
            data = (data - data.mean()) / (data.std() + 1e-8)
            
            # 调整大小到标准尺寸
            data = self._resize_volume(data, (96, 96, 96))
            
            # 添加batch和channel维度
            data = torch.FloatTensor(data).unsqueeze(0).unsqueeze(0)
            
            return data
            
        except Exception as e:
            logger.error(f"NCCT预处理失败: {e}")
            return None
    
    def preprocess_cta(self, cta_path):
        """预处理CTA数据"""
        try:
            # 加载NIfTI文件
            img = nib.load(cta_path)
            data = img.get_fdata()
            
            # 归一化
            data = (data - data.mean()) / (data.std() + 1e-8)
            
            # 调整大小到标准尺寸
            data = self._resize_volume(data, (96, 96, 96))
            
            # 添加batch和channel维度
            data = torch.FloatTensor(data).unsqueeze(0).unsqueeze(0)
            
            return data
            
        except Exception as e:
            logger.error(f"CTA预处理失败: {e}")
            return None
    
    def preprocess_ctp(self, ctp_path):
        """预处理CTP数据"""
        try:
            # 加载NIfTI文件
            img = nib.load(ctp_path)
            data = img.get_fdata()
            
            # 归一化
            data = (data - data.mean()) / (data.std() + 1e-8)
            
            # 调整大小到标准尺寸
            data = self._resize_volume(data, (96, 96, 96))
            
            # 添加batch和channel维度
            data = torch.FloatTensor(data).unsqueeze(0).unsqueeze(0)
            
            return data
            
        except Exception as e:
            logger.error(f"CTP预处理失败: {e}")
            return None
    
    def _resize_volume(self, volume, target_size):
        """调整体积大小"""
        from scipy.ndimage import zoom
        
        current_size = volume.shape
        zoom_factors = [target_size[i] / current_size[i] for i in range(len(current_size))]
        
        resized = zoom(volume, zoom_factors, order=1)
        return resized
    
    def predict_single_case(self, ncct_path, cta_path, ctp_path):
        """
        单例推理
        """
        logger.info("开始单例推理...")
        
        # 预处理数据
        ncct_data = self.preprocess_ncct(ncct_path)
        cta_data = self.preprocess_cta(cta_path)
        ctp_data = self.preprocess_ctp(ctp_path)
        
        if any(x is None for x in [ncct_data, cta_data, ctp_data]):
            logger.error("数据预处理失败")
            return None
        
        # 移动到设备
        ncct_data = ncct_data.to(self.device)
        cta_data = cta_data.to(self.device)
        ctp_data = ctp_data.to(self.device)
        
        # 推理
        with torch.no_grad():
            predictions = self.inference.predict(ncct_data, cta_data, ctp_data)
            
            # 生成报告
            report = self.inference.generate_report(predictions)
        
        return {
            'predictions': predictions,
            'report': report
        }
    
    def predict_batch(self, data_list, output_dir):
        """
        批量推理
        """
        logger.info(f"开始批量推理，共{len(data_list)}个病例...")
        
        results = []
        
        for i, case_data in enumerate(tqdm(data_list, desc="批量推理")):
            try:
                # 推理
                result = self.predict_single_case(
                    case_data['ncct'],
                    case_data['cta'],
                    case_data['ctp']
                )
                
                if result is not None:
                    # 保存结果
                    case_id = case_data.get('case_id', f'case_{i}')
                    self._save_case_results(case_id, result, output_dir)
                    results.append({
                        'case_id': case_id,
                        'success': True,
                        'report': result['report']
                    })
                else:
                    results.append({
                        'case_id': case_data.get('case_id', f'case_{i}'),
                        'success': False,
                        'error': '推理失败'
                    })
                    
            except Exception as e:
                logger.error(f"病例 {case_data.get('case_id', f'case_{i}')} 推理失败: {e}")
                results.append({
                    'case_id': case_data.get('case_id', f'case_{i}'),
                    'success': False,
                    'error': str(e)
                })
        
        # 保存批量结果
        self._save_batch_results(results, output_dir)
        
        return results
    
    def _save_case_results(self, case_id, result, output_dir):
        """保存单例结果"""
        case_dir = Path(output_dir) / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存分割结果
        seg_pred = result['predictions']['segmentation'][0, 1].cpu().numpy()
        seg_img = nib.Nifti1Image(seg_pred, affine=np.eye(4))
        nib.save(seg_img, case_dir / 'segmentation_pred.nii.gz')
        
        # 保存检测结果
        det_pred = result['predictions']['detection'][0].cpu().numpy()
        np.save(case_dir / 'detection_pred.npy', det_pred)
        
        # 保存评分结果
        score_pred = result['predictions']['scoring'][0].cpu().numpy()
        np.save(case_dir / 'scoring_pred.npy', score_pred)
        
        # 保存报告
        with open(case_dir / 'report.json', 'w') as f:
            json.dump(result['report'], f, indent=2)
        
        logger.info(f"病例 {case_id} 结果已保存到 {case_dir}")
    
    def _save_batch_results(self, results, output_dir):
        """保存批量结果"""
        results_file = Path(output_dir) / 'batch_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # 统计信息
        successful = sum(1 for r in results if r['success'])
        total = len(results)
        
        logger.info(f"批量推理完成: {successful}/{total} 成功")
        
        # 保存统计报告
        stats = {
            'total_cases': total,
            'successful_cases': successful,
            'failed_cases': total - successful,
            'success_rate': successful / total if total > 0 else 0
        }
        
        with open(Path(output_dir) / 'batch_stats.json', 'w') as f:
            json.dump(stats, f, indent=2)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='统一多模态卒中分诊模型推理')
    parser.add_argument('--model_path', type=str, required=True, help='模型路径')
    parser.add_argument('--config_path', type=str, required=True, help='配置文件路径')
    parser.add_argument('--ncct_path', type=str, help='NCCT文件路径（单例推理）')
    parser.add_argument('--cta_path', type=str, help='CTA文件路径（单例推理）')
    parser.add_argument('--ctp_path', type=str, help='CTP文件路径（单例推理）')
    parser.add_argument('--data_list', type=str, help='数据列表文件路径（批量推理）')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 创建推理引擎
    engine = StrokeTriageInferenceEngine(
        args.model_path, 
        args.config_path, 
        args.device
    )
    
    if args.ncct_path and args.cta_path and args.ctp_path:
        # 单例推理
        logger.info("执行单例推理...")
        result = engine.predict_single_case(
            args.ncct_path,
            args.cta_path,
            args.ctp_path
        )
        
        if result:
            # 保存结果
            engine._save_case_results('single_case', result, args.output_dir)
            logger.info("单例推理完成")
        else:
            logger.error("单例推理失败")
    
    elif args.data_list:
        # 批量推理
        logger.info("执行批量推理...")
        
        # 加载数据列表
        with open(args.data_list, 'r') as f:
            data_list = json.load(f)
        
        # 批量推理
        results = engine.predict_batch(data_list, args.output_dir)
        logger.info("批量推理完成")
    
    else:
        logger.error("请提供单例推理路径或批量推理数据列表")

if __name__ == "__main__":
    main()
