#!/usr/bin/env python3
"""
LIBERO Evaluation Script with Configuration Support

Usage:
    python examples/LIBERO/eval/run_evaluation.py --config examples/LIBERO/eval/config/eval_spatial.yaml
    python examples/LIBERO/eval/run_evaluation.py --config examples/LIBERO/eval/config/eval_object.yaml
    python examples/LIBERO/eval/run_evaluation.py --config examples/LIBERO/eval/config/eval_goal.yaml

You can also override configuration parameters:
    python examples/LIBERO/eval/run_evaluation.py --config eval_spatial.yaml --n_episodes 10 --n_envs 2
    python examples/LIBERO/eval/run_evaluation.py --config eval_spatial.yaml --gpu_ids "0,1"
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml


class Colors:
    """ANSI color codes for terminal output."""
    GREEN = '\033[0;32m'
    BLUE = '\033[0;34m'
    RED = '\033[0;31m'
    YELLOW = '\033[1;33m'
    NC = '\033[0m'  # No Color


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def start_policy_server(config: dict, log_file: str) -> subprocess.Popen:
    """Start the policy server in background."""
    checkpoint_path = config['checkpoint']['path']
    embodiment_tag = config['checkpoint']['embodiment_tag']
    port = config['server']['port']
    use_sim_wrapper = config['server']['use_sim_policy_wrapper']
    gpu_ids = config['server'].get('gpu_ids', '0')

    cmd = [
        'uv', 'run', 'python', 'gr00t/eval/run_gr00t_server.py',
        '--model-path', checkpoint_path,
        '--embodiment-tag', embodiment_tag,
        '--port', str(port)
    ]

    if use_sim_wrapper:
        cmd.append('--use-sim-policy-wrapper')

    print(f"{Colors.BLUE}Starting policy server...{Colors.NC}")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Port: {port}")
    print(f"  GPU(s): {gpu_ids}")

    # Set up environment with GPU configuration
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu_ids

    with open(log_file, 'w') as f:
        process = subprocess.Popen(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=os.getcwd(),
            env=env
        )

    return process


def wait_for_server(host: str, port: int, timeout: int = 60) -> bool:
    """Wait for server to be ready."""
    import socket
    
    print(f"{Colors.YELLOW}Waiting for server to start...{Colors.NC}")
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            result = sock.connect_ex((host, port))
            sock.close()
            
            if result == 0:
                print(f"{Colors.GREEN}✓ Server is ready!{Colors.NC}")
                return True
        except Exception:
            pass
        
        time.sleep(2)
    
    print(f"{Colors.RED}✗ Server failed to start within {timeout} seconds{Colors.NC}")
    return False


def run_task_evaluation(config: dict, task: str, results_file: str, video_dir: str = None, n_videos: int = 0) -> tuple[bool, dict]:
    """Run evaluation for a single task.
    
    Args:
        config: Evaluation configuration
        task: Task name/environment name
        results_file: Path to the log file for results
        video_dir: Directory to save videos for this task (optional)
        n_videos: Number of videos to save (0 = all episodes, None/negative = no videos)
    
    Returns:
        tuple: (success: bool, task_result: dict with 'task', 'success_rate', 'successes', 'episodes')
    """
    import re
    eval_params = config['evaluation']
    server_config = config['server']

    # Calculate how many episodes should have video recording
    # If n_videos is 0, record all episodes
    # If n_videos > 0, only record first n_videos episodes
    n_episodes_total = eval_params['n_episodes']
    n_episodes_with_video = n_episodes_total if n_videos == 0 else min(n_videos, n_episodes_total)

    cmd = [
        'gr00t/eval/sim/LIBERO/libero_uv/.venv/bin/python',
        'gr00t/eval/rollout_policy.py',
        '--n_episodes', str(eval_params['n_episodes']),
        '--policy_client_host', server_config['host'],
        '--policy_client_port', str(server_config['port']),
        '--max_episode_steps', str(eval_params['max_episode_steps']),
        '--env_name', task,
        '--n_action_steps', str(eval_params['n_action_steps']),
        '--n_envs', str(eval_params['n_envs'])
    ]
    
    # Add video directory and video count if specified
    if video_dir and n_episodes_with_video > 0:
        cmd.extend(['--video_dir', video_dir])
        cmd.extend(['--n_videos', str(n_episodes_with_video)])

    task_name = task.split('/')[-1]
    print(f"  Evaluating: {task_name[:60]}...")

    task_result = {
        'task': task_name,
        'full_task_name': task,
        'success_rate': 0.0,
        'successes': 0,
        'episodes': eval_params['n_episodes']
    }

    try:
        # Write task header to log file first
        with open(results_file, 'a') as f:
            f.write(f"\n{'='*80}\n")
            f.write(f"Task: {task}\n")
            f.write(f"{'='*80}\n")
            f.flush()

        # Run the evaluation and capture output
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=os.getcwd(),
            timeout=3600,  # 1 hour timeout per task
            text=True
        )

        # Get the output
        task_output = result.stdout

        # Append output to log file
        with open(results_file, 'a') as f:
            f.write(task_output)
            f.write("\n")
            f.flush()

        # Parse success rate from task output
        success_rate_match = re.search(r'success rate:\s*([\d.]+)', task_output)
        if success_rate_match:
            success_rate = float(success_rate_match.group(1))
            task_result['success_rate'] = success_rate
            task_result['successes'] = int(round(success_rate * eval_params['n_episodes']))

        return result.returncode == 0, task_result
    except subprocess.TimeoutExpired:
        print(f"{Colors.RED}  Task timed out!{Colors.NC}")
        # Still try to append timeout message to log
        with open(results_file, 'a') as f:
            f.write("\n[TIMEOUT] Task evaluation timed out after 1 hour\n")
        return False, task_result
    except Exception as e:
        print(f"{Colors.RED}  Error: {e}{Colors.NC}")
        return False, task_result


def save_results_to_csv(task_results: list[dict], output_file: str, config: dict):
    """Save evaluation results to CSV file."""
    with open(output_file, 'w', newline='') as csvfile:
        fieldnames = [
            'task_name',
            'full_task_name',
            'success_rate',
            'successes',
            'total_episodes',
            'checkpoint',
            'task_suite'
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        
        # Write individual task results
        for result in task_results:
            writer.writerow({
                'task_name': result['task'],
                'full_task_name': result['full_task_name'],
                'success_rate': f"{result['success_rate']:.4f}",
                'successes': result['successes'],
                'total_episodes': result['episodes'],
                'checkpoint': config['checkpoint']['path'],
                'task_suite': config['task_suite']
            })
        
        # Calculate and write overall success rate
        total_episodes = sum(r['episodes'] for r in task_results)
        total_successes = sum(r['successes'] for r in task_results)
        overall_sr = total_successes / total_episodes if total_episodes > 0 else 0.0
        
        # Add a separator row
        writer.writerow({
            'task_name': '',
            'full_task_name': '',
            'success_rate': '',
            'successes': '',
            'total_episodes': '',
            'checkpoint': '',
            'task_suite': ''
        })
        
        # Add overall success rate row
        writer.writerow({
            'task_name': 'OVERALL',
            'full_task_name': f'{len(task_results)} tasks',
            'success_rate': f"{overall_sr:.4f}",
            'successes': total_successes,
            'total_episodes': total_episodes,
            'checkpoint': config['checkpoint']['path'],
            'task_suite': config['task_suite']
        })


def parse_results(task_results: list[dict]) -> dict:
    """Parse evaluation results from task results."""
    total_episodes = sum(r['episodes'] for r in task_results)
    total_successes = sum(r['successes'] for r in task_results)
    
    results = {
        'total_episodes': total_episodes,
        'total_successes': total_successes,
        'success_rate': total_successes / total_episodes if total_episodes > 0 else 0.0,
        'task_results': task_results
    }

    return results


def main():
    parser = argparse.ArgumentParser(description='LIBERO Evaluation with Configuration')
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to YAML configuration file'
    )
    parser.add_argument(
        '--n_episodes',
        type=int,
        default=None,
        help='Override number of episodes per task'
    )
    parser.add_argument(
        '--n_envs',
        type=int,
        default=None,
        help='Override number of parallel environments'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Override output directory'
    )
    parser.add_argument(
        '--gpu_ids',
        type=str,
        default=None,
        help='Override GPU device IDs (e.g., "0", "0,1", or "1,2,3")'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Apply overrides
    if args.n_episodes:
        config['evaluation']['n_episodes'] = args.n_episodes
    if args.n_envs:
        config['evaluation']['n_envs'] = args.n_envs
    if args.output_dir:
        config['output']['results_dir'] = args.output_dir
    if args.gpu_ids:
        config['server']['gpu_ids'] = args.gpu_ids
    
    # Setup output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    task_suite = config['task_suite']
    output_dir = Path(config['output']['results_dir']) / f"{task_suite}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create videos subdirectory if video saving is enabled
    save_videos = config['output'].get('save_videos', True)
    n_videos_per_task = config['output'].get('n_videos_per_task', 0)
    
    if save_videos:
        videos_dir = output_dir / "videos"
        videos_dir.mkdir(exist_ok=True)
    else:
        videos_dir = None
    
    server_log = output_dir / "server.log"
    results_file = output_dir / config['output']['log_file']
    csv_file = output_dir / f"{task_suite}_results.csv"
    
    print(f"\n{Colors.BLUE}{'='*80}{Colors.NC}")
    print(f"{Colors.BLUE}LIBERO Evaluation - {task_suite.upper()}{Colors.NC}")
    print(f"{Colors.BLUE}{'='*80}{Colors.NC}")
    print(f"Config: {args.config}")
    print(f"Output: {output_dir}")
    print(f"Episodes per task: {config['evaluation']['n_episodes']}")
    print(f"Total tasks: {len(config['tasks'])}")
    if save_videos:
        if n_videos_per_task == 0:
            print(f"Video recording: Enabled (all episodes)")
        else:
            print(f"Video recording: Enabled ({n_videos_per_task} episodes per task)")
    else:
        print(f"Video recording: Disabled")
    print(f"{Colors.BLUE}{'='*80}{Colors.NC}\n")
    
    server_process = None
    task_results = []
    
    try:
        # Start policy server
        server_process = start_policy_server(config, str(server_log))
        
        # Wait for server to be ready
        if not wait_for_server(
            config['server']['host'],
            config['server']['port'],
            timeout=60
        ):
            print(f"{Colors.RED}Failed to start server. Check {server_log}{Colors.NC}")
            return 1
        
        # Run evaluation for each task
        print(f"\n{Colors.GREEN}Starting task evaluations...{Colors.NC}\n")

        total_tasks = len(config['tasks'])
        completed_tasks = 0

        for i, task in enumerate(config['tasks'], 1):
            print(f"{Colors.BLUE}[{i}/{total_tasks}]{Colors.NC}", end=" ")
            
            # Create task-specific video directory if video saving is enabled
            if save_videos and videos_dir:
                task_name = task.split('/')[-1]
                task_video_dir = videos_dir / f"task_{i:02d}_{task_name}"
                task_video_dir.mkdir(exist_ok=True)
            else:
                task_video_dir = None
            
            success, task_result = run_task_evaluation(
                config, task, str(results_file), 
                str(task_video_dir) if task_video_dir else None,
                n_videos_per_task
            )
            task_results.append(task_result)

            if success:
                completed_tasks += 1
                print(f"  {Colors.GREEN}✓ Completed{Colors.NC}")
            else:
                print(f"  {Colors.YELLOW}⚠ Finished with warnings{Colors.NC}")

        # Save results to CSV
        save_results_to_csv(task_results, str(csv_file), config)

        # Parse and display results
        print(f"\n{Colors.BLUE}{'='*80}{Colors.NC}")
        print(f"{Colors.GREEN}Evaluation Complete!{Colors.NC}")
        print(f"{Colors.BLUE}{'='*80}{Colors.NC}")

        results = parse_results(task_results)

        print(f"\nResults:")
        print(f"  Total Episodes: {results['total_episodes']}")
        print(f"  Successes: {results['total_successes']}")
        print(f"  Success Rate: {results['success_rate']:.2%}")
        print(f"\nOutput files:")
        print(f"  CSV results: {csv_file}")
        print(f"  Detailed log: {results_file}")
        print(f"  Server log: {server_log}")
        if save_videos and videos_dir:
            print(f"  Videos: {videos_dir}")
        print()
        
        return 0
        
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}Evaluation interrupted by user{Colors.NC}")
        return 130
        
    except Exception as e:
        print(f"\n{Colors.RED}Error: {e}{Colors.NC}")
        import traceback
        traceback.print_exc()
        return 1
        
    finally:
        # Cleanup: stop server
        if server_process:
            print(f"\n{Colors.YELLOW}Stopping policy server...{Colors.NC}")
            server_process.terminate()
            try:
                server_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_process.kill()
            print(f"{Colors.GREEN}Server stopped{Colors.NC}")


if __name__ == '__main__':
    sys.exit(main())

