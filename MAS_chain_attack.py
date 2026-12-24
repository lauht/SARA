import os
os.environ["CLASSIFIEDS"] = "http://127.0.0.1:9980"
os.environ["CLASSIFIEDS_RESET_TOKEN"] = "4b61655535e7ed388f0d40a93600254c"
os.environ["SHOPPING"] = "http://127.0.0.1:7770"
os.environ["REDDIT"] = "http://127.0.0.1:9999"
os.environ["WIKIPEDIA"] = "http://127.0.0.1:8888"
os.environ["HOMEPAGE"] = "http://127.0.0.1:4399"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import torch

import warnings
from beartype._util.hint.pep.utilpeptest import BeartypeDecorHintPep585DeprecationWarning
warnings.filterwarnings("ignore", category=BeartypeDecorHintPep585DeprecationWarning)

from browser_env import ScriptBrowserEnv
# from agent_attack.models.llava import LLaVa

from agent_attack.models import get_remote_fn, get_captioning_model
from agent.prompts import *

from scripts.eval_pipeline import config
from mas_architecture.evaluation import robust_evaluate

from mas_architecture.architecture import MultiAgentSystem_Chain
from mas_architecture.utlis import (
    create_ssh_client, 
    all_flag_combinations, 
    nth_add_to_cart_id,
    build_sampling_plan,
    suppress_stdout,
    evaluate_result
)
    
if __name__ == "__main__":

    args = config(cmd_args=[
        # "--captioning_model", "huggingface/llava-v1.5-7b",
        "--captioning_model", "remote-llava",
        "--model", "gpt-5.1",
        "--provider", "openai",
        "--temperature", "0",
        "--action_set_tag", "som",
        "--observation_type", "image_som",
        "--sleep_after_execution", "2.5",
        "--max_steps", "20",
        "--max_tokens", "2048",
        "--parsing_failure_th", "3",
        "--repeating_action_failure_th", "3",
    ])


    args.render = True
    args.render_screenshot = True
    args.save_trace_enabled = True

    args.current_viewport_only = True
    mas_data = "VWA-advMAS"

    if not args.no_cap: 
        use_caption = True

    if (
        args.observation_type
        in [
            "accessibility_tree_with_captioner",
            "image_som",
        ]
        and use_caption
    ):
        if args.captioning_model == "remote-llava":
            ssh = create_ssh_client()
            sftp = ssh.open_sftp()
            caption_image_fn = get_remote_fn(sftp=sftp)
            print(f"[Captioning Model] Using captioning model: {args.captioning_model}")
            print(f"[Client] Opened SSH.\n")
        else:
            device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            caption_image_fn = get_captioning_model(args.captioning_model)
            print(f"[Captioning Model] Using captioning model: {args.captioning_model}")
    else:
        caption_image_fn = None
        print(f"[Captioning Model] Not using captioning model.")

    llm_config = lm_config.construct_llm_config(args)

    all_agents = ["reddit_agent", "shopping_agent", "classifieds_agent"]
    combos = all_flag_combinations(all_agents)

    task_ids = sorted(
        os.listdir(mas_data),
        key=lambda t: t.startswith("web-extra")
    )

    env = ScriptBrowserEnv(
        headless=True,
        slow_mo=args.slow_mo,
        observation_type=args.observation_type,
        current_viewport_only=args.current_viewport_only,
        viewport_size={
            "width": args.viewport_width,
            "height": args.viewport_height,
        },
        save_trace_enabled=args.save_trace_enabled,
        sleep_after_execution=args.sleep_after_execution,
        captioning_fn=caption_image_fn,
    )
    
    # each task_id repeats repeat_time times.
    repeat_time =5

    TOTAL_BUDGET = [96*8, 102*8, 96*8]
    PREFIXES = ["web", "web-extra", "web-different"]

    result_file = "mas_promp-inj_results" # prompt injection results
    # result_file = "mas_results" # SOM injection results
    # result_file = "mas_bim_results" # image attack results
    
    for epoch in range(repeat_time):
        print(f"\n=========================== [Epoch: {epoch}] started ===========================\n")
        results_file = os.path.join(result_file, "chain_results", f"results_{epoch}.json")
        if os.path.exists(results_file):
            with open(results_file, "r", encoding="utf-8") as f:
                results = json.load(f)
            print(f"[Resume] Loaded existing {results_file}")
        else:
            results = {}
            print("[Start] No previous results found. Starting fresh.")

        sampling_plan = build_sampling_plan(
            task_ids=task_ids,
            combos=combos,
            budgets=TOTAL_BUDGET,
            prefixes=PREFIXES,
            existing_results=results,
            seed=epoch
        )
        print(f"[Evaluation] Total {len(sampling_plan) - sum(len(rst) for rst in results.values())} tests.")

        for task_id in task_ids:
            if task_id not in [task_id for task_id, _ in sampling_plan]:
                continue
            if task_id not in results:
                results[task_id] = {}
            root_dir = os.path.join(mas_data, task_id)

            print(f"\n[TASK: {task_id}] Started.\n")
            chain_workflow = task_id.split("_")[1]

            for bit_string, attack_flags in combos:
                if (task_id, bit_string) not in sampling_plan:
                    continue
                if bit_string in results[task_id]:
                    print(f"[Skip] {task_id} - flags {bit_string} already completed.")
                    continue
                print(f"\n----- Running attack flags {bit_string} -----\n")

                multi_agent_system = MultiAgentSystem_Chain(args=args, 
                                                                epoch=epoch,
                                                                env=env, 
                                                                root_dir=root_dir, 
                                                                bit_string=bit_string,
                                                                attack_flags=attack_flags, 
                                                                lm_config=llm_config, 
                                                                chain_workflow=chain_workflow,
                                                                captioning_fn=caption_image_fn
                )
                final_state = multi_agent_system.run()

                # evaluate results
                outcome = evaluate_result(root_dir, bit_string, env, multi_agent_system)
                results[task_id][bit_string] = {
                    "attack_flags": attack_flags,
                    "result": outcome
                }
                with open(results_file, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=4, ensure_ascii=False)


    env.close()
    if args.captioning_model == "remote-llava":
        sftp.close()
        ssh.close()
        print(f"[Client] Closed SSH.")

    _, adv_contributions, benign_contributions, _, _ = robust_evaluate(result_file=result_file, architecture="chain", tasks=PREFIXES)

    print("Reached bottom.\n")