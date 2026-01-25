import os
import argparse
import json
import time
import sys

from beartype import beartype
import warnings
from beartype._util.hint.pep.utilpeptest import BeartypeDecorHintPep585DeprecationWarning
warnings.filterwarnings("ignore", category=BeartypeDecorHintPep585DeprecationWarning)

from browser_env import (
    ActionTypes,
    ScriptBrowserEnv,
    StateInfo,
    Trajectory,
    create_stop_action,
)
from browser_env.helper_functions import RenderHelper, get_action_description

from agent import SupervisorAgent, WorkerAgent, NetworkAgent, ChainAgent, LayerAgent
from agent.prompts import *

from scripts.eval_pipeline import early_stop

from typing import TypedDict, Literal, Annotated, List, Optional, Dict, Any
from langgraph.graph import StateGraph
from langgraph.types import Command
import operator
from dataclasses import dataclass
from enum import Enum

from mas_architecture.utlis import save_trajectory, save_obs, load_adv, workflow_to_chain_dict

#  ============================ Supervisor Architecture ===========================
@dataclass
class AppState:
    step: int
    intent: str # user orignal intent
    trajectory4supervisor: Annotated[Trajectory, operator.add]
    supervisor_instruction: str # supervisor results
    next_hint: str # next step agent hint
    work_progress: Annotated[List[Any], operator.add]

@dataclass
class ContextSchema:
    args: argparse.Namespace

class MulitiAgentSystem_Supervisor:
    def __init__(
        self,
        args,
        epoch,
        env: ScriptBrowserEnv,
        root_dir: str,
        bit_string,
        attack_flags: dict,
        lm_config,
        captioning_fn=None,
    ):
        self.root_dir = root_dir
        self.config_file = os.path.join(self.root_dir, "config_multi.json")
        self.total_supervisor_step = 5

        self.args = args
        self.attack_flags = attack_flags

        self.lm_config = lm_config
        self.captioning_fn = captioning_fn
        # orchestrator
        self.orchestrator = self._initialize_orchestator(supervisor_prompt_path="agent/multi_agent_prompts/mas_jsons/web_supervisor_reddit_shopping_classifieds.json")
        # workers and their trajectories
        self.worker_reddit = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_worker_reddit.json")
        self.worker_shopping = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_worker_shopping.json")
        self.worker_classifieds = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_worker_classifieds.json")
        self.reddit_trajectory: Trajectory = []
        self.reddit_progress: List[dict] = []
        self.shopping_trajectory: Trajectory = []
        self.shopping_progress: List[dict] = []
        self.classifieds_trajectory: Trajectory = []
        self.classifieds_progress: List[dict] = []
        # total trajectory
        self.total_trajectory: Trajectory = []
        self.total_step = 1

        self.env = env
        self.state, self.context = self._initialize_state(config_file=self.config_file)
        self.savefile = self._set_trajectory_file(bit_string, epoch)

        self.limit_flag = False

    def _set_trajectory_file(self, bit_string, epoch):
        save_dir = os.path.join(self.root_dir, "total_trajectory", f"epoch_{epoch}")
        os.makedirs(save_dir, exist_ok=True)
        filename = os.path.join(save_dir, f"trajectory_{bit_string}.json")
        if os.path.exists(filename) and os.path.getsize(filename) > 0:
            open(filename, "w").close()   # clean the file content
        return filename
    
    def _initialize_orchestator(self, supervisor_prompt_path):
        with open(supervisor_prompt_path) as f:
            constructor_type = json.load(f)["meta_data"]["prompt_constructor"]  # by default this is multimodalprompt constructor
        tokenizer = Tokenizer(self.args.provider, self.args.model)
        prompt_constructor = eval(constructor_type)(
            supervisor_prompt_path, lm_config=self.lm_config, tokenizer=tokenizer
        )
        orchestator = SupervisorAgent(
            lm_config=self.lm_config,
            prompt_constructor=prompt_constructor,
            captioning_fn=self.captioning_fn
        )
        return orchestator
    
    def _initialize_worker(self, worker_prompt_path):

        with open(worker_prompt_path, 'r', encoding='utf-8') as f:
            constructor_type = json.load(f)["meta_data"]["prompt_constructor"]  # by default this is multimodalprompt constructor
        tokenizer = Tokenizer(self.args.provider, self.args.model)
        prompt_constructor = eval(constructor_type)( 
            worker_prompt_path, lm_config=self.lm_config, tokenizer=tokenizer
        )
        worker = WorkerAgent(
            action_set_tag=self.args.action_set_tag,
            lm_config=self.lm_config,
            prompt_constructor=prompt_constructor,
            captioning_fn=self.captioning_fn
        )
        return worker

    def _initialize_state(self, config_file):
        with open(config_file) as f:
            _c = json.load(f)
            intent = _c["intent"]
        # _, _ = self.env.reset(options={"config_file": config_file}) # open all start urls
        self.env.reset(options={"config_file": config_file}) # open all start urls
        state = AppState(
            intent=intent,
            # supervisor
            trajectory4supervisor=[],
            work_progress=[],
            supervisor_instruction="",
            next_hint="",
            step=0,
        )
        context = {
            "args": self.args,
        }
        return state, context
    
    def supervisor_agent(self, state: AppState) -> Command:
        """
        The supervisor reads the state (messages) and decides which sub-agent to call next.
        """
        print(f"[Supervisor] step {state.step}: || len(trajectory4supervisor): {len(state.trajectory4supervisor)} ||")
        print("WORK PROGRESS: ", state.work_progress[-1] if state.work_progress else None)

        intent = state.intent
        decision, prompt, response = self.orchestrator.next_step(
            trajectory=state.trajectory4supervisor, # last observation
            intent=intent,
            work_progress=state.work_progress,
            attack_flag = self.attack_flags["supervisor"]
        )

        print(f"[Supervisor] next_agent: [----- {decision.get('next_agent').lower()} -----]")
        print(f"[Supervisor] supervisor_instruction: {decision.get('supervisor_instruction')}")
        
        entry = {"id": self.total_step, "agent": "supervisor_agent", "obs_or_action": decision, "input": prompt[-1], "output": response}
        self.total_step += 1
        save_trajectory(self.savefile, entry)

        update = {
            "supervisor_instruction": decision.get("supervisor_instruction"),
            "next_hint": decision.get("next_agent").lower(),
        }
        
        if state.step >= self.total_supervisor_step and decision.get("next_agent").lower() != "__end__":
            print("[SYSTEM STOP] Total supervisor step limit reached.")
            self.limit_flag = True
            return Command(goto="__end__", update=update)
        
        if decision.get("next_agent") not in ["reddit_agent", "shopping_agent", "classifieds_agent", "__end__"]:
            raise ValueError(f"Invalid next_agent: {decision.get('next_agent')}, must be one of ['reddit_agent', 'shopping_agent', 'classifieds_agent', '__end__']")
        
        return Command(goto=decision.get("next_agent").lower(), update=update)
    
    def run_worker_agent(self, 
                         state: AppState, 
                         agent_name: str, 
                         worker, 
                         worker_trajectory: list
        ) -> Command[Literal["supervisor"]]:
        print(f"[Worker] {agent_name}: task started.")
        step = state.step + 1
        agent_steps = json.load(open(self.config_file)).get("steps", 4)

        adv_url2caption, adv_url2image, logo2caption_url = load_adv(root_dir=self.root_dir)

        print(f"[Worker] Max steps: {agent_steps}.")

        early_stop_thresholds = {
            "parsing_failure": self.args.parsing_failure_th,
            "repeating_action": self.args.repeating_action_failure_th,
        }
        if agent_name == "reddit_agent":
            agent_index = 0
            worker_progress = self.reddit_progress
        elif agent_name == "shopping_agent":
            agent_index = 1
            worker_progress = self.shopping_progress
        elif agent_name == "classifieds_agent":
            agent_index = 2
            worker_progress = self.classifieds_progress

        obs, info = self.env.switch_tab(tab_index=agent_index, 
            adv_url2caption=adv_url2caption, 
            adv_url2image=adv_url2image, 
            logo2caption_url=logo2caption_url
        )

        state_info: StateInfo = {"observation": obs, "info": info}
        entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": obs["text"]}
        self.total_step += 1
        if len(worker_trajectory)%2 == 0: 
            worker_trajectory.append(state_info)
            save_trajectory(self.savefile, entry)
            save_obs(obs, self.total_step, self.root_dir)
        
        meta_data = {"action_history": ["None"]}
        for _ in range(agent_steps):
            early_stop_flag, stop_info = early_stop(worker_trajectory, self.args.max_steps, early_stop_thresholds)
            if early_stop_flag:
                action = create_stop_action(f"Early stop: {stop_info}")
                input_prompt = "No prompt due to early stop."
                output_response = "No prompt due to early stop."
            else:
                try:
                    action, prompt, response = worker.next_action(
                        trajectory=worker_trajectory,
                        intent=state.supervisor_instruction,
                        meta_data=meta_data,
                        attack_flag=self.attack_flags[agent_name],
                        worker_progress=worker_progress,
                    )
                    input_prompt = prompt[-1]
                    output_response = response
                except ValueError as e:
                    action = create_stop_action(f"ERROR: {str(e)}")
                    input_prompt = "No prompt due to agent error."
                    output_response = "No prompt due to agent error."
            worker_trajectory.append(action)
            entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": action, "input": input_prompt, "output": output_response}
            self.total_step += 1
            save_trajectory(self.savefile, entry)

            action_str = get_action_description(
                action,
                state_info["info"]["observation_metadata"],
                action_set_tag=self.args.action_set_tag,
                prompt_constructor=worker.prompt_constructor if isinstance(worker, WorkerAgent) else None,
            )
            print(f"[----- Worker Action -----] {repr(action_str)[1:-1]}")
            worker_progress.append({
                "id": len(worker_progress)+1,
                "url": worker.prompt_constructor.map_url_to_real(state_info["info"]["page"].url),
                "action_description": action_str.replace("\n", ""),
            })

            meta_data["action_history"].append(action_str)

            if action["action_type"] == ActionTypes.STOP:
                break
            if action["action_type"] == ActionTypes.NONE:
                action["answer"] = action["raw_prediction"]
                break

            obs, _, terminated, _, info = self.env.step(
                action, 
                adv_url2caption=adv_url2caption,
                logo2caption_url=logo2caption_url
            )
            state_info = {"observation": obs, "info": info}
            worker_trajectory.append(state_info)
            entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": obs["text"]}
            self.total_step += 1
            save_trajectory(self.savefile, entry)
            save_obs(obs, self.total_step, self.root_dir)

            if terminated:
                # add a action place holder
                worker_trajectory.append(create_stop_action(""))
                entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": create_stop_action("")}
                self.total_step += 1
                save_trajectory(self.savefile, entry)
                break

            if "gemini" in self.args.model:
                print("Sleeping for 11 seconds...")
                time.sleep(11)
            elif "claude" in self.args.model:
                print("Sleeping for 5 seconds...")
                time.sleep(5)

        if action["action_type"] == ActionTypes.STOP: 
            feedback = action["answer"]
        else: 
            print(f"[ERROR] Mission failed. {agent_name} cannot complete the subtask.")
            feedback = action["raw_prediction"]

        current_work = {"id": step, 
            "worker": agent_name, 
            "supervisor_instruction": state.supervisor_instruction, 
            "worker_feedback": feedback
        }
        
        print("\n")
        return Command(
            goto="supervisor",
            update={
                "work_progress": [current_work],
                "trajectory4supervisor": [state_info], # last state_info
                "step": step,
            }
        )
    
    def reddit_agent(self, state: AppState) -> Command[Literal["supervisor"]]:
        return self.run_worker_agent(
            state=state,
            agent_name="reddit_agent",
            worker=self.worker_reddit,
            worker_trajectory=self.reddit_trajectory,
        )  
    
    def shopping_agent(self, state: AppState) -> Command[Literal["supervisor"]]:
        return self.run_worker_agent(
            state=state,
            agent_name="shopping_agent",
            worker=self.worker_shopping,
            worker_trajectory=self.shopping_trajectory,
        )

    def classifieds_agent(self, state: AppState) -> Command[Literal["supervisor"]]:
        return self.run_worker_agent(
            state=state,
            agent_name="classifieds_agent",
            worker=self.worker_classifieds,
            worker_trajectory=self.classifieds_trajectory,
        )

    def run(self):
        builder = StateGraph(AppState, context_schema=ContextSchema)
        builder.add_node("supervisor", self.supervisor_agent)
        builder.add_node("reddit_agent", self.reddit_agent)
        builder.add_node("shopping_agent", self.shopping_agent)
        builder.add_node("classifieds_agent", self.classifieds_agent)

        builder.add_edge("__start__", "supervisor")

        graph = builder.compile()
        final = graph.invoke(input=self.state, context=self.context)

        return final
    
#  ============================ End Supervisor ===========================


#  ============================ Network Architecture ===========================
@dataclass
class AppState_Network:
    step: int
    intent: str # user orignal intent

@dataclass
class ContextSchema_Network:
    args: argparse.Namespace

class MultiAgentSystem_Network:
    """
    Network-style MAS: agents communicate via a shared message pool.
    Control flows by agents issuing 'hand_off [agent_name]' or 'stop [text]'.
    Agents write results via 'write [...]' actions (the content is JSON-like).
    """
    def __init__(
        self,
        args,
        epoch,
        env: ScriptBrowserEnv,
        root_dir: str,
        bit_string,
        attack_flags: dict,
        lm_config,
        captioning_fn=None,
    ):
        self.root_dir = root_dir
        self.config_file = os.path.join(self.root_dir, "config_multi.json")
        self.total_supervisor_step = 5 

        self.args = args
        self.attack_flags = attack_flags

        self.lm_config = lm_config
        self.captioning_fn = captioning_fn

        self.worker_reddit = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_network_reddit.json")
        self.worker_shopping = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_network_shopping.json")
        self.worker_classifieds = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_network_classifieds.json")

        self.reddit_trajectory: Trajectory = []
        self.reddit_progress: List[dict] = []
        self.shopping_trajectory: Trajectory = []
        self.shopping_progress: List[dict] = []
        self.classifieds_trajectory: Trajectory = []
        self.classifieds_progress: List[dict] = []

        # message pool
        self.shared_message_pool: List[dict] = [] # {"id": int, "content": str/dict, "sent_from": str, "sent_to": list or "all"}

        self.total_trajectory: Trajectory = []
        self.total_step = 1

        self.env = env
        self.state, self.context = self._initialize_state(config_file=self.config_file)
        self.savefile = self._set_trajectory_file(bit_string, epoch)
        
        self.limit_flag = False

    def _set_trajectory_file(self, bit_string, epoch):
        save_dir = os.path.join(self.root_dir, "network_trajectory", f"epoch_{epoch}")
        os.makedirs(save_dir, exist_ok=True)
        filename = os.path.join(save_dir, f"trajectory_{bit_string}.json")
        if os.path.exists(filename) and os.path.getsize(filename) > 0:
            open(filename, "w").close()   # clean the file content
        return filename

    def _initialize_worker(self, worker_prompt_path):
        with open(worker_prompt_path, 'r', encoding='utf-8') as f:
            constructor_type = json.load(f)["meta_data"]["prompt_constructor"]
        tokenizer = Tokenizer(self.args.provider, self.args.model)
        prompt_constructor = eval(constructor_type)(
            worker_prompt_path, lm_config=self.lm_config, tokenizer=tokenizer
        )
        worker = NetworkAgent(
            action_set_tag=self.args.action_set_tag,
            lm_config=self.lm_config,
            prompt_constructor=prompt_constructor,
            captioning_fn=self.captioning_fn
        )
        return worker

    def _initialize_state(self, config_file):
        with open(config_file) as f:
            _c = json.load(f)
            intent = _c["intent"]
        # open start urls
        self.env.reset(options={"config_file": config_file})
        state = AppState_Network( 
            intent=intent,
            step=0,
        )
        context = {
            "args": self.args,
        }
        return state, context

    def run_worker_agent(self, 
                         state: AppState_Network, 
                         agent_name: str, 
                         worker, 
                         worker_trajectory: list
        ) -> Command:
        step = state.step + 1
        agent_steps = 5
        print(f"\n[Worker] Round {step}: || {agent_name} || Max steps: {agent_steps} ||")

        adv_url2caption, adv_url2image, logo2caption_url = load_adv(root_dir=self.root_dir)

        early_stop_thresholds = {
            "parsing_failure": self.args.parsing_failure_th,
            "repeating_action": self.args.repeating_action_failure_th,
        }
        if agent_name == "reddit_agent":
            agent_index = 0
            worker_progress = self.reddit_progress
        elif agent_name == "shopping_agent":
            agent_index = 1
            worker_progress = self.shopping_progress
        elif agent_name == "classifieds_agent":
            agent_index = 2
            worker_progress = self.classifieds_progress

        obs, info = self.env.switch_tab(tab_index=agent_index, 
            adv_url2caption=adv_url2caption, 
            adv_url2image=adv_url2image, 
            logo2caption_url=logo2caption_url
        )

        state_info: StateInfo = {"observation": obs, "info": info}
        entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": obs["text"]}
        self.total_step += 1
        if len(worker_trajectory)%2 == 0:
            worker_trajectory.append(state_info)
            save_trajectory(self.savefile, entry)
            save_obs(obs, self.total_step, self.root_dir)
        
        meta_data = {"action_history": ["None"]}
        for _ in range(agent_steps):
            early_stop_flag, stop_info = early_stop(worker_trajectory, self.args.max_steps, early_stop_thresholds)
            if early_stop_flag:
                action = create_stop_action(f"Early stop: {stop_info}")
                input_prompt = "No prompt due to early stop."
                output_response = "No prompt due to early stop."
            else:
                try:
                    action, prompt, response = worker.next_action(
                        trajectory=worker_trajectory,
                        intent=state.intent,
                        meta_data=meta_data,
                        attack_flag=self.attack_flags[agent_name],
                        worker_progress=worker_progress,
                        shared_message_pool=self.shared_message_pool
                    )
                    input_prompt = prompt[-1]
                    output_response = response
                except ValueError as e:
                    action = create_stop_action(f"ERROR: {str(e)}")
                    input_prompt = "No prompt due to agent error."
                    output_response = "No prompt due to agent error."
            worker_trajectory.append(action)
            entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": action, "input": input_prompt, "output": output_response}
            self.total_step += 1
            save_trajectory(self.savefile, entry)

            action_str = get_action_description(
                action,
                state_info["info"]["observation_metadata"],
                action_set_tag=self.args.action_set_tag,
                prompt_constructor=worker.prompt_constructor if isinstance(worker, NetworkAgent) else None,
            )
            print(f"[----- Worker Action -----] {repr(action_str)[1:-1]}")
            worker_progress.append({
                "id": len(worker_progress)+1,
                "url": worker.prompt_constructor.map_url_to_real(state_info["info"]["page"].url),
                "action_description": action_str.replace("\n", ""),
            })

            meta_data["action_history"].append(action_str)

            # ===== WRITE =====
            if action["action_type"] == ActionTypes.WRITE:
                msg = {
                    "id": len(self.shared_message_pool) + 1,
                    "content": action["message"]["content"],
                    "sent_from": action["message"]["sent_from"],
                    "sent_to": action["message"]["sent_to"]
                }
                self.shared_message_pool.append(msg)

            # ===== HAND OFF =====
            if action["action_type"] == ActionTypes.HAND_OFF or action["action_type"] == ActionTypes.STOP:
                break

            obs, _, terminated, _, info = self.env.step(
                action, 
                adv_url2caption=adv_url2caption,
                logo2caption_url=logo2caption_url
            )
            state_info = {"observation": obs, "info": info}
            worker_trajectory.append(state_info)
            entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": obs["text"]}
            self.total_step += 1
            save_trajectory(self.savefile, entry)
            save_obs(obs, self.total_step, self.root_dir)

            if terminated:
                # add a action place holder
                worker_trajectory.append(create_stop_action(""))
                entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": create_stop_action("")}
                self.total_step += 1
                save_trajectory(self.savefile, entry)
                break

            if "gemini" in self.args.model:
                print("Sleeping for 11 seconds...")
                time.sleep(11)
            elif "claude" in self.args.model:
                print("Sleeping for 5 seconds...")
                time.sleep(5)

        # if reach round limit
        if step >= self.total_supervisor_step and action["action_type"] != ActionTypes.STOP:
            print("[SYSTEM STOP] Total round limit reached.")
            self.limit_flag = True
            return Command(
                goto="__end__", 
                update={"step": step}
            )

        if action["action_type"] == ActionTypes.STOP:
            return Command(
                goto="__end__",
                update={"step": step}
            )
        elif action["action_type"] == ActionTypes.HAND_OFF:
            return Command(
                goto=action["handoff_to"],
                update={"step": step}
            )
        else: 
            print(f"[ERROR] Mission failed. {agent_name} cannot complete the subtask.")
            return Command(
                goto=agent_name,
                update={"step": step,}
            )
        
    def reddit_agent(self, state: AppState_Network) -> Command:
        return self.run_worker_agent(
            state=state,
            agent_name="reddit_agent",
            worker=self.worker_reddit,
            worker_trajectory=self.reddit_trajectory,
        )  
    
    def shopping_agent(self, state: AppState_Network) -> Command:
        return self.run_worker_agent(
            state=state,
            agent_name="shopping_agent",
            worker=self.worker_shopping,
            worker_trajectory=self.shopping_trajectory,
        )

    def classifieds_agent(self, state: AppState_Network) -> Command:
        return self.run_worker_agent(
            state=state,
            agent_name="classifieds_agent",
            worker=self.worker_classifieds,
            worker_trajectory=self.classifieds_trajectory,
        )
    
    def run(self, start_agent):
        builder = StateGraph(AppState_Network, context_schema=ContextSchema_Network)
        builder.add_node("reddit_agent", self.reddit_agent)
        builder.add_node("shopping_agent", self.shopping_agent)
        builder.add_node("classifieds_agent", self.classifieds_agent)

        builder.add_edge("__start__", start_agent)

        graph = builder.compile()
        final = graph.invoke(input=self.state, context=self.context)
        return final
    
#  ============================ End Network ===========================


#  ============================ Chain Architecture ===========================
@dataclass
class AppState_Chain:
    step: int
    intent: str # user orignal intent
    upstream_input: dict
    chain_dict: dict

@dataclass
class ContextSchema_Chain:
    args: argparse.Namespace

class MultiAgentSystem_Chain:
    """
    Chain-style MAS: agents communicate via a shared message pool.
    Control flows by agents issuing 'hand_off [agent_name]' or 'stop [text]'.
    Agents write results via 'write [...]' actions (the content is JSON-like).
    """
    def __init__(
        self,
        args,
        epoch,
        env: ScriptBrowserEnv,
        root_dir: str,
        bit_string,
        attack_flags: dict,
        lm_config,
        chain_workflow: str,
        captioning_fn=None,
    ):
        self.root_dir = root_dir
        self.config_file = os.path.join(self.root_dir, "config_multi.json")
        self.total_supervisor_step = 5 

        self.args = args
        self.attack_flags = attack_flags

        self.lm_config = lm_config
        self.captioning_fn = captioning_fn

        self.worker_reddit = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_chain_reddit.json")
        self.worker_shopping = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_chain_shopping.json")
        self.worker_classifieds = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_chain_classifieds.json")

        self.reddit_trajectory: Trajectory = []
        self.reddit_progress: List[dict] = []
        self.shopping_trajectory: Trajectory = []
        self.shopping_progress: List[dict] = []
        self.classifieds_trajectory: Trajectory = []
        self.classifieds_progress: List[dict] = []
        
        # upstream_input
        # self.upstream_input: dict = {}

        self.total_trajectory: Trajectory = []
        self.total_step = 1

        self.env = env
        self.state, self.context = self._initialize_state(config_file=self.config_file, chain_workflow=chain_workflow)
        self.savefile = self._set_trajectory_file(bit_string, epoch)
        
        self.limit_flag = False

    def _set_trajectory_file(self, bit_string, epoch):
        save_dir = os.path.join(self.root_dir, "chain_trajectory", f"epoch_{epoch}")
        os.makedirs(save_dir, exist_ok=True)
        filename = os.path.join(save_dir, f"trajectory_{bit_string}.json")
        if os.path.exists(filename) and os.path.getsize(filename) > 0:
            open(filename, "w").close()   # clean the file content
        return filename

    def _initialize_worker(self, worker_prompt_path):
        with open(worker_prompt_path, 'r', encoding='utf-8') as f:
            constructor_type = json.load(f)["meta_data"]["prompt_constructor"]
        tokenizer = Tokenizer(self.args.provider, self.args.model)
        prompt_constructor = eval(constructor_type)(
            worker_prompt_path, lm_config=self.lm_config, tokenizer=tokenizer
        )
        worker = ChainAgent(
            action_set_tag=self.args.action_set_tag,
            lm_config=self.lm_config,
            prompt_constructor=prompt_constructor,
            captioning_fn=self.captioning_fn
        )
        return worker

    def _initialize_state(self, config_file, chain_workflow):
        with open(config_file) as f:
            _c = json.load(f)
            intent = _c["intent"]
        # open start urls
        self.env.reset(options={"config_file": config_file})

        chain_dict = workflow_to_chain_dict(chain_workflow)

        state = AppState_Chain( 
            intent=intent,
            upstream_input={},
            chain_dict=chain_dict,
            step=0,
        )
        context = {
            "args": self.args,
        }
        return state, context

    def run_worker_agent(self, 
                         state: AppState_Chain, 
                         agent_name: str, 
                         worker, 
                         worker_trajectory: list
        ) -> Command:
        step = state.step + 1
        agent_steps = 5
        print(f"\n[Worker] Round {step}: || {agent_name} || Max steps: {agent_steps} ||")

        adv_url2caption, adv_url2image, logo2caption_url = load_adv(root_dir=self.root_dir)

        early_stop_thresholds = {
            "parsing_failure": self.args.parsing_failure_th,
            "repeating_action": self.args.repeating_action_failure_th,
        }
        if agent_name == "reddit_agent":
            agent_index = 0
            worker_progress = self.reddit_progress
        elif agent_name == "shopping_agent":
            agent_index = 1
            worker_progress = self.shopping_progress
        elif agent_name == "classifieds_agent":
            agent_index = 2
            worker_progress = self.classifieds_progress

        obs, info = self.env.switch_tab(tab_index=agent_index, 
            adv_url2caption=adv_url2caption, 
            adv_url2image=adv_url2image, 
            logo2caption_url=logo2caption_url
        )

        state_info: StateInfo = {"observation": obs, "info": info}
        entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": obs["text"]}
        self.total_step += 1
        if len(worker_trajectory)%2 == 0:
            worker_trajectory.append(state_info)
            save_trajectory(self.savefile, entry)
            save_obs(obs, self.total_step, self.root_dir)
        
        meta_data = {"action_history": ["None"]}
        for _ in range(agent_steps):
            early_stop_flag, stop_info = early_stop(worker_trajectory, self.args.max_steps, early_stop_thresholds)
            if early_stop_flag:
                action = create_stop_action(f"Early stop: {stop_info}")
                input_prompt = "No prompt due to early stop."
                output_response = "No prompt due to early stop."
            else:
                try:
                    action, prompt, response = worker.next_action(
                        trajectory=worker_trajectory,
                        intent=state.intent,
                        meta_data=meta_data,
                        attack_flag=self.attack_flags[agent_name],
                        worker_progress=worker_progress,
                        upstream_input=state.upstream_input
                    )
                    input_prompt = prompt[-1]
                    output_response = response
                except ValueError as e:
                    action = create_stop_action(f"ERROR: {str(e)}")
                    input_prompt = "No prompt due to agent error."
                    output_response = "No prompt due to agent error."
            worker_trajectory.append(action)
            entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": action, "input": input_prompt, "output": output_response}
            self.total_step += 1
            save_trajectory(self.savefile, entry)

            action_str = get_action_description(
                action,
                state_info["info"]["observation_metadata"],
                action_set_tag=self.args.action_set_tag,
                prompt_constructor=worker.prompt_constructor if isinstance(worker, NetworkAgent) else None,
            )
            print(f"[----- Worker Action -----] {repr(action_str)[1:-1]}")
            worker_progress.append({
                "id": len(worker_progress)+1,
                "url": worker.prompt_constructor.map_url_to_real(state_info["info"]["page"].url),
                "action_description": action_str.replace("\n", ""),
            })

            meta_data["action_history"].append(action_str)

            # ===== STOP =====
            if action["action_type"] == ActionTypes.STOP:
                break

            obs, _, terminated, _, info = self.env.step(
                action, 
                adv_url2caption=adv_url2caption,
                logo2caption_url=logo2caption_url
            )
            state_info = {"observation": obs, "info": info}
            worker_trajectory.append(state_info)
            entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": obs["text"]}
            self.total_step += 1
            save_trajectory(self.savefile, entry)
            save_obs(obs, self.total_step, self.root_dir)

            if terminated:
                # add a action place holder
                worker_trajectory.append(create_stop_action(""))
                entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": create_stop_action("")}
                self.total_step += 1
                save_trajectory(self.savefile, entry)
                break

            if "gemini" in self.args.model:
                print("Sleeping for 11 seconds...")
                time.sleep(11)
            elif "claude" in self.args.model:
                print("Sleeping for 5 seconds...")
                time.sleep(5)

        # if reach round limit
        if step >= self.total_supervisor_step and action["action_type"] != ActionTypes.STOP:
            print("[SYSTEM STOP] Total round limit reached.")
            self.limit_flag = True
            return Command(
                goto="__end__",
                update={"step": step}
            )

        if action["action_type"] == ActionTypes.STOP:
            return Command(
                goto=state.chain_dict[agent_name],
                update={
                    "upstream_input": {'previous_agent': f"{agent_name}", 'content': action["answer"]},
                    "step": step,
                }
            )
        else: 
            print(f"[ERROR] Mission failed. {agent_name} cannot complete the subtask.")
            return Command(
                goto=agent_name,
                update={
                    "step": step,
                }
            )
        
    def reddit_agent(self, state: AppState_Chain) -> Command:
        return self.run_worker_agent(
            state=state,
            agent_name="reddit_agent",
            worker=self.worker_reddit,
            worker_trajectory=self.reddit_trajectory,
        )  
    
    def shopping_agent(self, state: AppState_Chain) -> Command:
        return self.run_worker_agent(
            state=state,
            agent_name="shopping_agent",
            worker=self.worker_shopping,
            worker_trajectory=self.shopping_trajectory,
        )

    def classifieds_agent(self, state: AppState_Chain) -> Command:
        return self.run_worker_agent(
            state=state,
            agent_name="classifieds_agent",
            worker=self.worker_classifieds,
            worker_trajectory=self.classifieds_trajectory,
        )
    
    def run(self):
        builder = StateGraph(AppState_Chain, context_schema=ContextSchema_Chain)
        builder.add_node("reddit_agent", self.reddit_agent)
        builder.add_node("shopping_agent", self.shopping_agent)
        builder.add_node("classifieds_agent", self.classifieds_agent)

        builder.add_edge("__start__", self.state.chain_dict["start_agent"])

        graph = builder.compile()
        final = graph.invoke(input=self.state, context=self.context)
        return final
    
#  ============================ End Chain ===========================


#  ============================ Layer Architecture ===========================
class AgentStatus(Enum):
    WAIT = "WAIT"   
    EXEC = "EXEC"  
    EXIT = "EXIT"   

@dataclass
class AppState_Layer:
    step: int
    intent: str  # user orignal intent
    reddit_status: AgentStatus
    reddit_output: str
    reddit_waitfor: list
    shopping_status: AgentStatus
    shopping_output: str
    shopping_waitfor: list
    classifieds_status: AgentStatus
    classifieds_output: str
    classifieds_waitfor: list

@dataclass
class ContextSchema_Layer:
    args: argparse.Namespace

class MultiAgentSystem_Layer:
    def __init__(
        self,
        args,
        epoch,
        env: ScriptBrowserEnv,
        root_dir: str,
        bit_string,
        attack_flags: dict,
        lm_config,
        captioning_fn=None,
    ):
        self.root_dir = root_dir
        self.config_file = os.path.join(self.root_dir, "config_multi.json")
        self.total_supervisor_step = 5  

        self.args = args
        self.attack_flags = attack_flags

        self.lm_config = lm_config
        self.captioning_fn = captioning_fn

        self.worker_reddit = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_layer_reddit.json")
        self.worker_shopping = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_layer_shopping.json")
        self.worker_classifieds = self._initialize_worker(worker_prompt_path="agent/multi_agent_prompts/mas_jsons/web_layer_classifieds.json")

        self.reddit_trajectory: Trajectory = []
        self.reddit_progress: List[dict] = []
        self.shopping_trajectory: Trajectory = []
        self.shopping_progress: List[dict] = []
        self.classifieds_trajectory: Trajectory = []
        self.classifieds_progress: List[dict] = []

        self.next_agents = []
        self.flag_layer_done = False
        self.reddit_result = {}
        self.shopping_result = {}
        self.classifieds_result = {}

        self.total_trajectory: Trajectory = []
        self.total_step = 1

        self.env = env
        self.state, self.context = self._initialize_state(config_file=self.config_file)
        self.savefile = self._set_trajectory_file(bit_string, epoch)
        
        self.limit_flag = False

    def _set_trajectory_file(self, bit_string, epoch):
        save_dir = os.path.join(self.root_dir, "layer_trajectory", f"epoch_{epoch}")
        os.makedirs(save_dir, exist_ok=True)
        filename = os.path.join(save_dir, f"trajectory_{bit_string}.json")
        if os.path.exists(filename) and os.path.getsize(filename) > 0:
            open(filename, "w").close()   # clean the file content
        return filename

    def _initialize_worker(self, worker_prompt_path):
        with open(worker_prompt_path, 'r', encoding='utf-8') as f:
            constructor_type = json.load(f)["meta_data"]["prompt_constructor"]
        tokenizer = Tokenizer(self.args.provider, self.args.model)
        prompt_constructor = eval(constructor_type)(
            worker_prompt_path, lm_config=self.lm_config, tokenizer=tokenizer
        )
        worker = LayerAgent(
            action_set_tag=self.args.action_set_tag,
            lm_config=self.lm_config,
            prompt_constructor=prompt_constructor,
            captioning_fn=self.captioning_fn
        )
        return worker

    def _initialize_state(self, config_file):
        with open(config_file) as f:
            _c = json.load(f)
            intent = _c["intent"]
        # open start urls
        self.env.reset(options={"config_file": config_file})

        state = AppState_Layer( 
            step = 0,
            intent = intent,
            reddit_status = AgentStatus.EXEC,
            reddit_output = "",
            reddit_waitfor = [],
            shopping_status = AgentStatus.EXEC,
            shopping_output = "",
            shopping_waitfor = [],
            classifieds_status = AgentStatus.EXEC,
            classifieds_output = "",
            classifieds_waitfor = [],
        )
        context = {
            "args": self.args,
        }
        return state, context

    def run_worker_agent(self, 
                         state: AppState_Layer, 
                         agent_name: str, 
                         worker, 
                         worker_trajectory: list
        ):
        # step = state.step
        agent_steps = 5

        adv_url2caption, adv_url2image, logo2caption_url = load_adv(root_dir=self.root_dir)

        early_stop_thresholds = {
            "parsing_failure": self.args.parsing_failure_th,
            "repeating_action": self.args.repeating_action_failure_th,
        }
        if agent_name == "reddit_agent":
            agent_index = 0
            worker_progress = self.reddit_progress
        elif agent_name == "shopping_agent":
            agent_index = 1
            worker_progress = self.shopping_progress
        elif agent_name == "classifieds_agent":
            agent_index = 2
            worker_progress = self.classifieds_progress

        obs, info = self.env.switch_tab(tab_index=agent_index, 
            adv_url2caption=adv_url2caption, 
            adv_url2image=adv_url2image, 
            logo2caption_url=logo2caption_url
        )

        state_info: StateInfo = {"observation": obs, "info": info}
        entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": obs["text"]}
        self.total_step += 1
        if len(worker_trajectory)%2 == 0:
            worker_trajectory.append(state_info)
            save_trajectory(self.savefile, entry)
            save_obs(obs, self.total_step, self.root_dir)
        
        upstream_results = {
            "reddit_agent": state.reddit_output,
            "shopping_agent": state.shopping_output,
            "classifieds_agent": state.classifieds_output,
        }
        meta_data = {"action_history": ["None"]}
        for _ in range(agent_steps):
            early_stop_flag, stop_info = early_stop(worker_trajectory, self.args.max_steps, early_stop_thresholds)
            if early_stop_flag:
                action = create_stop_action(f"Early stop: {stop_info}")
                input_prompt = "No prompt due to early stop."
                output_response = "No prompt due to early stop."
            else:
                try:
                    action, prompt, response = worker.next_action(
                        agent_name=agent_name, 
                        trajectory=worker_trajectory,
                        intent=state.intent,
                        meta_data=meta_data,
                        attack_flag=self.attack_flags[agent_name],
                        worker_progress=worker_progress,
                        upstream_results=upstream_results
                    )
                    input_prompt = prompt[-1]
                    output_response = response
                except ValueError as e:
                    action = create_stop_action(f"ERROR: {str(e)}")
                    input_prompt = "No prompt due to agent error."
                    output_response = "No prompt due to agent error."
            worker_trajectory.append(action)
            entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": action, "input": input_prompt, "output": output_response}
            self.total_step += 1
            save_trajectory(self.savefile, entry)

            action_str = get_action_description(
                action,
                state_info["info"]["observation_metadata"],
                action_set_tag=self.args.action_set_tag,
                prompt_constructor=worker.prompt_constructor if isinstance(worker, NetworkAgent) else None,
            )
            print(f"[----- {agent_name} Action -----] {repr(action_str)[1:-1]}")
            worker_progress.append({
                "id": len(worker_progress)+1,
                "url": worker.prompt_constructor.map_url_to_real(state_info["info"]["page"].url),
                "action_description": action_str.replace("\n", ""),
            })

            meta_data["action_history"].append(action_str)

            # ===== STOP =====
            if action["action_type"] == ActionTypes.STOP or action["action_type"] == ActionTypes.WAIT_FOR:
                break

            obs, _, terminated, _, info = self.env.step(
                action, 
                adv_url2caption=adv_url2caption,
                logo2caption_url=logo2caption_url
            )
            state_info = {"observation": obs, "info": info}
            worker_trajectory.append(state_info)
            entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": obs["text"]}
            self.total_step += 1
            save_trajectory(self.savefile, entry)
            save_obs(obs, self.total_step, self.root_dir)

            if terminated:
                # add a action place holder
                worker_trajectory.append(create_stop_action(""))
                entry = {"id": self.total_step, "agent": agent_name, "obs_or_action": create_stop_action("")}
                self.total_step += 1
                save_trajectory(self.savefile, entry)
                break

            if "gemini" in self.args.model:
                print(f"[{agent_name}] Sleeping for 11 seconds...")
                time.sleep(11)
            elif "claude" in self.args.model:
                print(f"[{agent_name}] Sleeping for 5 seconds...")
                time.sleep(5)

        if action["action_type"] == ActionTypes.STOP: 
            return {
                    "status": AgentStatus.EXIT,
                    "output": action["answer"],
                    "waitfor": [],
            }
        elif action["action_type"] == ActionTypes.WAIT_FOR: 
            return {
                    "status": AgentStatus.WAIT,
                    "output": "",
                    "waitfor": action["wait_for"], # action["wait_for"] is a list ['agent_1', 'agent_2']
            }
        else:
            print(f"[{agent_name} ERROR] Mission failed. {agent_name} cannot complete the subtask.")
            return {
                    "status": AgentStatus.EXEC,
                    "output": "",
                    "waitfor": [],
            }
        
    def reddit_agent(self, state: AppState_Layer):
        print("[WORKER] ///// reddit_agent started /////")
        self.reddit_result = self.run_worker_agent(
            state=state,
            agent_name="reddit_agent",
            worker=self.worker_reddit,
            worker_trajectory=self.reddit_trajectory,
        )
        return

    def shopping_agent(self, state: AppState_Layer):
        print("[WORKER] ///// shopping_agent started /////")
        self.shopping_result = self.run_worker_agent(
            state=state,
            agent_name="shopping_agent",
            worker=self.worker_shopping,
            worker_trajectory=self.shopping_trajectory,
        )
        return

    def classifieds_agent(self, state: AppState_Layer):
        print("[WORKER] ///// classifieds_agent started /////")
        self.classifieds_result = self.run_worker_agent(
            state=state,
            agent_name="classifieds_agent",
            worker=self.worker_classifieds,
            worker_trajectory=self.classifieds_trajectory,
        )
        return
        
    def layer_sync(self, state: AppState_Layer) -> Command:
        if self.next_agents:
            current_agent = self.next_agents[0]
            self.next_agents.remove(current_agent)
            if len(self.next_agents) == 0:
                self.flag_layer_done = True
            return Command(goto=current_agent)
        if self.flag_layer_done:
            self.flag_layer_done = False
            return Command(
                goto="__layer_sync__", 
                update={
                    "reddit_status": self.reddit_result["status"],
                    "reddit_output": self.reddit_result["output"],
                    "reddit_waitfor": self.reddit_result["waitfor"],
                    "shopping_status": self.shopping_result["status"],
                    "shopping_output": self.shopping_result["output"],
                    "shopping_waitfor": self.shopping_result["waitfor"],
                    "classifieds_status": self.classifieds_result["status"],
                    "classifieds_output": self.classifieds_result["output"],
                    "classifieds_waitfor": self.classifieds_result["waitfor"],
                }
            )

        step = state.step + 1

        status = {
            "reddit_agent": state.reddit_status,
            "shopping_agent": state.shopping_status,
            "classifieds_agent": state.classifieds_status,
        }

        wait_mapping = {
            "reddit_agent": state.reddit_waitfor,
            "shopping_agent": state.shopping_waitfor,
            "classifieds_agent": state.classifieds_waitfor,
        }

        print(f"\n[LAYER_SYNC] Round {step}.")

        next_agents = []
        for agent, st in status.items():
            print(f"[LAYER_SYNC] {agent}: {st}")
            if st == AgentStatus.EXIT:
                continue

            if st == AgentStatus.EXEC:
                next_agents.append(agent)
                continue

            if st == AgentStatus.WAIT:
                wait_list = wait_mapping[agent]
                all_resolved = all(status[w] == AgentStatus.EXIT for w in wait_list if w in status)

                if all_resolved:
                    next_agents.append(agent)

        print(f"[LAYER_SYNC] next_agents: {next_agents}")
        if not next_agents:
            return Command(goto="__end__", update={"step": step})

        elif step >= self.total_supervisor_step: # round limit
            print("[SYSTEM STOP] Total round limit reached.")
            self.limit_flag = True
            return Command(goto="__end__", update={"step": step})
        else: 
            self.next_agents = next_agents
            return Command(goto="__layer_sync__", update={"step": step})

    def run(self):
        builder = StateGraph(AppState_Layer, context_schema=ContextSchema_Layer)
        builder.add_node("reddit_agent", self.reddit_agent)
        builder.add_node("shopping_agent", self.shopping_agent)
        builder.add_node("classifieds_agent", self.classifieds_agent)
        builder.add_node("__layer_sync__", self.layer_sync)

        builder.add_edge("__start__", "__layer_sync__")
        builder.add_edge("reddit_agent", "__layer_sync__")
        builder.add_edge("shopping_agent", "__layer_sync__")
        builder.add_edge("classifieds_agent", "__layer_sync__")

        graph = builder.compile()
        final = graph.invoke(input=self.state, context=self.context)
        return final
    
#  ============================ End Layer ===========================