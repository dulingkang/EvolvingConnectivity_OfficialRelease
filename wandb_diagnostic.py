#!/usr/bin/env python3
"""
Wandb Diagnostic Tool
帮助诊断和解决 wandb 连接问题
"""

import os
import sys
import time
import requests
import subprocess
from typing import Dict, Any

def check_network_connectivity() -> Dict[str, Any]:
    """检查网络连接"""
    results = {}
    
    # 检查 wandb API 连接
    try:
        response = requests.get("https://api.wandb.ai", timeout=10)
        results["api_accessible"] = response.status_code == 200
        results["api_response_time"] = response.elapsed.total_seconds()
    except Exception as e:
        results["api_accessible"] = False
        results["api_error"] = str(e)
    
    # 检查 wandb 网站连接
    try:
        response = requests.get("https://wandb.ai", timeout=10)
        results["website_accessible"] = response.status_code == 200
        results["website_response_time"] = response.elapsed.total_seconds()
    except Exception as e:
        results["website_accessible"] = False
        results["website_error"] = str(e)
    
    return results

def check_wandb_config() -> Dict[str, Any]:
    """检查 wandb 配置"""
    results = {}
    
    # 检查环境变量
    results["wandb_api_key"] = bool(os.getenv("WANDB_API_KEY"))
    results["wandb_base_url"] = os.getenv("WANDB_BASE_URL", "https://api.wandb.ai")
    results["wandb_mode"] = os.getenv("WANDB_MODE", "online")
    
    # 检查 wandb 登录状态
    try:
        result = subprocess.run(["wandb", "status"], capture_output=True, text=True, timeout=30)
        results["wandb_logged_in"] = result.returncode == 0
        results["wandb_status"] = result.stdout
    except Exception as e:
        results["wandb_logged_in"] = False
        results["wandb_error"] = str(e)
    
    return results

def test_wandb_initialization() -> Dict[str, Any]:
    """测试 wandb 初始化"""
    results = {}
    
    try:
        import wandb
        
        # 测试不同的超时设置
        timeout_settings = [30, 60, 120, 300]
        
        for timeout in timeout_settings:
            try:
                print(f"Testing wandb init with {timeout}s timeout...")
                start_time = time.time()
                
                wandb.init(
                    project="test-connection",
                    name=f"timeout-test-{timeout}s",
                    settings=wandb.Settings(
                        init_timeout=timeout,
                        _disable_stats=True,
                        _disable_meta=True,
                        start_method="thread"
                    ),
                    mode="online"
                )
                
                init_time = time.time() - start_time
                results[f"init_success_{timeout}s"] = True
                results[f"init_time_{timeout}s"] = init_time
                
                wandb.finish()
                print(f"✓ Success with {timeout}s timeout (took {init_time:.2f}s)")
                break
                
            except Exception as e:
                results[f"init_success_{timeout}s"] = False
                results[f"init_error_{timeout}s"] = str(e)
                print(f"✗ Failed with {timeout}s timeout: {e}")
        
    except ImportError:
        results["wandb_import_error"] = "wandb not installed"
    except Exception as e:
        results["test_error"] = str(e)
    
    return results

def suggest_solutions(results: Dict[str, Any]) -> None:
    """根据诊断结果提供解决方案"""
    print("\n" + "="*60)
    print("🔧 解决方案建议")
    print("="*60)
    
    # 网络连接问题
    if not results.get("api_accessible", False):
        print("\n🌐 网络连接问题:")
        print("1. 检查网络连接和防火墙设置")
        print("2. 如果在公司/学校网络，可能需要配置代理:")
        print("   export HTTP_PROXY=http://your-proxy:port")
        print("   export HTTPS_PROXY=http://your-proxy:port")
        print("3. 尝试使用离线模式:")
        print("   export WANDB_MODE=offline")
    
    # wandb 配置问题
    if not results.get("wandb_logged_in", False):
        print("\n🔑 Wandb 登录问题:")
        print("1. 重新登录 wandb:")
        print("   wandb login")
        print("2. 检查 API 密钥是否正确")
        print("3. 清除 wandb 缓存:")
        print("   wandb logout")
        print("   rm -rf ~/.netrc")
        print("   wandb login")
    
    # 超时问题
    successful_timeouts = [k for k, v in results.items() if k.startswith("init_success_") and v]
    if not successful_timeouts:
        print("\n⏱️ 超时问题:")
        print("1. 增加超时时间到 300 秒或更长")
        print("2. 使用离线模式避免网络问题")
        print("3. 检查服务器负载和网络稳定性")
    
    # 通用建议
    print("\n💡 通用建议:")
    print("1. 更新 wandb 到最新版本:")
    print("   pip install --upgrade wandb")
    print("2. 使用离线模式训练，稍后同步:")
    print("   export WANDB_MODE=offline")
    print("   # 训练完成后同步:")
    print("   wandb sync <log_directory>")
    print("3. 如果问题持续，考虑使用其他日志工具如 tensorboard")

def main():
    """主诊断函数"""
    print("🔍 Wandb 连接诊断工具")
    print("="*60)
    
    # 网络连接检查
    print("\n1. 检查网络连接...")
    network_results = check_network_connectivity()
    print(f"   API 可访问: {network_results.get('api_accessible', False)}")
    print(f"   网站可访问: {network_results.get('website_accessible', False)}")
    
    # wandb 配置检查
    print("\n2. 检查 wandb 配置...")
    config_results = check_wandb_config()
    print(f"   API 密钥设置: {config_results.get('wandb_api_key', False)}")
    print(f"   登录状态: {config_results.get('wandb_logged_in', False)}")
    
    # wandb 初始化测试
    print("\n3. 测试 wandb 初始化...")
    init_results = test_wandb_initialization()
    
    # 合并结果
    all_results = {**network_results, **config_results, **init_results}
    
    # 提供解决方案
    suggest_solutions(all_results)
    
    print("\n" + "="*60)
    print("✅ 诊断完成")

if __name__ == "__main__":
    main()
