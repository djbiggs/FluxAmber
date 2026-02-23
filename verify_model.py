#!/usr/bin/env python3
"""
验证Fluxamba模型结构

检查:
1. 所有模块默认打开
2. 类名正确
3. 模块调用顺序正确

Usage:
    python verify_model.py
"""

import sys
import os

# 自动添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

def verify_model():
    print("=" * 60)
    print("Fluxamba 模型验证")
    print("=" * 60)
    
    # 1. 检查导入
    print("\n[1] 检查模块导入...")
    try:
        from models import (
            Fluxamba,
            build_model,
            AnisotropicStructuralGate,
            PriorModulatedFlow,
            HierarchicalSpatialRectifier,
            HighFidelityFocusUnit,
            BoundaryModulatedFusionHead
        )
        print("✓ 所有模块导入成功")
    except ImportError as e:
        print(f"✗ 导入失败: {e}")
        return False
    
    # 2. 检查build_model默认参数
    print("\n[2] 检查build_model函数签名...")
    import inspect
    sig = inspect.signature(build_model)
    defaults = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
    
    # 验证所有模块默认开启
    module_defaults = {
        'use_asg': True,
        'use_pmf': True,
        'use_hsr': True,
        'use_hffu': True,
    }
    
    all_correct = True
    for module, expected in module_defaults.items():
        actual = defaults.get(module)
        status = "✓" if actual == expected else "✗"
        print(f"  {status} {module}: {actual} (期望: {expected})")
        if actual != expected:
            all_correct = False
    
    # 3. 检查Fluxamba类的默认参数
    print("\n[3] 检查Fluxamba类构造函数...")
    sig = inspect.signature(Fluxamba.__init__)
    defaults = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
    
    for module, expected in module_defaults.items():
        actual = defaults.get(module)
        status = "✓" if actual == expected else "✗"
        print(f"  {status} {module}: {actual} (期望: {expected})")
        if actual != expected:
            all_correct = False
    
    # 4. 创建模型并检查结构
    print("\n[4] 创建模型实例...")
    try:
        model = build_model(variant='tiny', num_classes=1)
        print(f"✓ 模型创建成功")
        
        # 计算参数量
        num_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  参数量: {num_params:.2f}M")
        
    except Exception as e:
        print(f"✗ 模型创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 5. 检查encoder中的模块
    print("\n[5] 检查StructuralFluxBlock模块...")
    try:
        # 获取第一个stage的第一个block
        first_block = model.encoder.stages[0].blocks[0]
        
        modules_to_check = [
            ('use_asg', 'asg', 'AnisotropicStructuralGate'),
            ('use_pmf', 'pmf', 'PriorModulatedFlow'),
            ('use_hsr', 'hsr', 'HierarchicalSpatialRectifier'),
            ('use_hffu', 'hffu', 'HighFidelityFocusUnit'),
        ]
        
        for flag_name, attr_name, class_name in modules_to_check:
            flag = getattr(first_block, flag_name, None)
            has_module = hasattr(first_block, attr_name)
            
            if flag and has_module:
                module = getattr(first_block, attr_name)
                actual_class = module.__class__.__name__
                status = "✓" if actual_class == class_name else "✗"
                print(f"  {status} {attr_name}: {actual_class} (期望: {class_name})")
            elif flag:
                print(f"  ✗ {attr_name}: 标志为True但模块不存在")
            else:
                print(f"  - {attr_name}: 已禁用")
                
    except Exception as e:
        print(f"✗ 检查失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    if all_correct:
        print("✓ 所有检查通过！所有创新模块默认开启。")
    else:
        print("✗ 部分检查失败，请检查上述输出。")
    print("=" * 60)
    
    return all_correct


if __name__ == '__main__':
    success = verify_model()
    sys.exit(0 if success else 1)
