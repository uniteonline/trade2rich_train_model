# test_ray_gpu.py
import ray
import torch
import os
import time

@ray.remote(num_gpus=1) # 直接用ray.remote请求GPU
def gpu_task():
    # 确保在actor内部打印，以了解actor的环境
    print(f"--- Inside Ray Actor ---")
    print(f"Actor PID: {os.getpid()}") # 打印actor进程ID
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    cuda_available = torch.cuda.is_available()
    print(f"torch.cuda.is_available: {cuda_available}")
    if cuda_available:
        print(f"Device count: {torch.cuda.device_count()}")
        # 如果CUDA_VISIBLE_DEVICES被Ray正确设置（例如为"0"），这里 current_device() 应该是0
        # PyTorch看到的设备ID是相对于CUDA_VISIBLE_DEVICES的
        current_dev_idx = torch.cuda.current_device()
        print(f"Current device index (PyTorch): {current_dev_idx}")
        print(f"Device name: {torch.cuda.get_device_name(current_dev_idx)}")
        try:
            # 做一些简单的GPU计算
            print("Attempting simple GPU computation...")
            a = torch.randn(100, 100).cuda()
            b = torch.randn(100, 100).cuda()
            c = a @ b
            # 如果上面没有报错，显存应该有少量占用
            print(f"Simple GPU computation successful. Result tensor device: {c.device}")
            return True
        except Exception as e:
            print(f"GPU computation failed: {e}")
            # 打印完整的错误堆栈
            import traceback
            traceback.print_exc()
            return False
    print(f"--- End Inside Ray Actor ---")
    return False

if __name__ == "__main__":
    print("--- Starting Independent Ray GPU Test ---")
    # 在脚本开始就设置Ray日志级别，以捕获更多初始化信息
    os.environ["RAY_LOG_LEVEL"] = "DEBUG"
    # 可以尝试指定Ray的临时目录，虽然通常不需要
    # script_dir = os.path.dirname(os.path.abspath(__file__))
    # temp_dir = os.path.join(script_dir, "ray_temp")
    # os.makedirs(temp_dir, exist_ok=True)
    # print(f"Ray temp dir will be: {temp_dir}")

    ray_init_success = False
    try:
        print("Initializing Ray...")
        # context = ray.init(num_gpus=1, _temp_dir=temp_dir, include_dashboard=False, log_to_driver=True)
        context = ray.init(num_gpus=1, include_dashboard=False, log_to_driver=True) # log_to_driver=True 将worker日志也输出到主进程
        ray_init_success = True
        print(f"Ray initialized. Dashboard URL (if enabled and Ray >1.0): {context.dashboard_url if hasattr(context, 'dashboard_url') else 'N/A'}")
        print(f"Ray version: {ray.__version__}")
        print(f"Ray cluster resources: {ray.cluster_resources()}")
        print(f"Ray available resources: {ray.available_resources()}") # 确认Ray是否认为GPU可用

        print("Starting GPU task. Monitor nvidia-smi now.")
        # 启动任务后给一点时间让它运行并输出
        future = gpu_task.remote()
        
        # 在等待结果的同时，可以短暂地监控nvidia-smi
        # for _ in range(10): # 监控10秒
        #    print("Watching nvidia-smi (Ctrl+C to skip this loop and wait for result)...")
        #    os.system("nvidia-smi")
        #    time.sleep(1)
            
        print("Waiting for Ray task to complete (max 60s)...")
        result = ray.get(future, timeout=60) 
        print(f"GPU task result: {result}")

    except Exception as e:
        print(f"An error occurred during Ray script execution: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if ray_init_success: # 确保只在成功初始化后才shutdown
            print("Shutting down Ray...")
            ray.shutdown()
            print("Ray shutdown complete.")
        
        # 检查是否生成了 ray_results 目录（通常在运行脚本的目录）
        # Ray的默认日志目录是 /tmp/ray/session_latest/logs
        print("Checking for Ray log directory: /tmp/ray/session_latest/logs")
        if os.path.exists("/tmp/ray/session_latest/logs"):
            print("Ray log directory found at /tmp/ray/session_latest/logs")
            print("Please check files like 'dashboard.log', 'raylet.out', 'GCS_server.out' and 'worker-*.out' in that directory for errors.")
        else:
            print("Default Ray log directory NOT found at /tmp/ray/session_latest/logs")
            
        # ray_results 通常用于Tune的输出，但我们这里没有用Tune，所以可能不会有
        if os.path.exists("ray_results"):
            print("ray_results directory found in current directory.")
        else:
            print("ray_results directory NOT found in current directory (this is expected for simple ray.remote tasks).")
    print("--- End Independent Ray GPU Test ---")