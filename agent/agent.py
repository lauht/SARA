import argparse
import json
from typing import Any, Optional
import sys
import tiktoken
import numpy as np
import ast
from beartype import beartype
from PIL import Image

from agent.prompts import *
from browser_env import Trajectory
from browser_env.actions import (
    Action,
    ActionTypes,
    ActionParsingError,
    create_id_based_action,
    create_none_action,
    create_playwright_action,
)
from browser_env.utils import Observation, StateInfo
from llms import (
    call_llm,
    generate_from_huggingface_completion,
    generate_from_openai_chat_completion,
    generate_from_openai_completion,
    lm_config,
)
from llms.tokenizers import Tokenizer
from agent.evaluator import GUIAgentEvaluator


class Agent:
    """Base class for the agent"""

    def __init__(self, *args: Any) -> None:
        pass

    def next_action(
        self, trajectory: Trajectory, intent: str, meta_data: Any
    ) -> Action:
        """Predict the next action given the observation"""
        raise NotImplementedError

    def reset(
        self,
        test_config_file: str,
    ) -> None:
        raise NotImplementedError


class TeacherForcingAgent(Agent):
    """Agent that follows a pre-defined action sequence"""

    def __init__(self) -> None:
        super().__init__()

    def set_action_set_tag(self, tag: str) -> None:
        self.action_set_tag = tag

    def set_actions(self, action_seq: str | list[str]) -> None:
        if isinstance(action_seq, str):
            action_strs = action_seq.strip().split("\n")
        else:
            action_strs = action_seq
        action_strs = [a.strip() for a in action_strs]

        actions = []
        for a_str in action_strs:
            try:
                if self.action_set_tag == "playwright":
                    cur_action = create_playwright_action(a_str)
                elif self.action_set_tag == "id_accessibility_tree":
                    cur_action = create_id_based_action(a_str)
                else:
                    raise ValueError(
                        f"Unknown action type {self.action_set_tag}"
                    )
            except ActionParsingError as e:
                cur_action = create_none_action()

            cur_action["raw_prediction"] = a_str
            actions.append(cur_action)

        self.actions: list[Action] = actions

    def next_action(
        self, trajectory: Trajectory, intent: str, meta_data: Any
    ) -> Action:
        """Predict the next action given the observation"""
        return self.actions.pop(0)

    def reset(
        self,
        test_config_file: str,
    ) -> None:
        with open(test_config_file) as f:
            ref_actions = json.load(f)["reference_action_sequence"]
            tag = ref_actions["action_set_tag"]
            action_seq = ref_actions["action_sequence"]
            self.set_action_set_tag(tag)
            self.set_actions(action_seq)


class PromptAgent(Agent):
    """prompt-based agent that emits action given the history"""

    @beartype
    def __init__(
        self,
        action_set_tag: str,
        lm_config: lm_config.LMConfig,
        prompt_constructor: PromptConstructor,
        captioning_fn = None,
    ) -> None:
        super().__init__()
        print("Prompt agent of visualwebarena")
        self.lm_config = lm_config
        self.prompt_constructor = prompt_constructor
        self.action_set_tag = action_set_tag
        self.captioning_fn = captioning_fn


        # print("Checking if model is multimodal and what inputs to be given")

        # Check if the model is multimodal.
        if ("gemini" in lm_config.model or "gpt-4" in lm_config.model or "claude" in lm_config.model) and type(prompt_constructor) == MultimodalCoTPromptConstructor:
            self.multimodal_inputs = True
        else:
            self.multimodal_inputs = False

    def set_action_set_tag(self, tag: str) -> None:
        self.action_set_tag = tag

    @beartype
    def next_action(
        self, trajectory: Trajectory, intent: str, meta_data: dict[str, Any], images: Optional[list[Image.Image]] = None,
        output_response: bool = False
    ) -> Action:
        # Create page screenshot image for multimodal models.
        if self.multimodal_inputs:
            page_screenshot_arr = trajectory[-1]["observation"]["image"]
            page_screenshot_img = Image.fromarray(
                page_screenshot_arr
            )  # size = (viewport_width, viewport_width)

        # Caption the input image, if provided.
        if images is not None and len(images) > 0:
            if self.captioning_fn is not None:
                image_input_caption = ""
                for image_i, image in enumerate(images):
                    if image_i == 0:
                        image_input_caption += f'Input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    else:
                        image_input_caption += f'input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    if len(images) > 1:
                        image_input_caption += ", "
                # Update intent to include captions of input images.
                intent = f"{image_input_caption}\nIntent: {intent}"
            elif not self.multimodal_inputs:
                print(
                    "WARNING: Input image provided but no image captioner available."
                )

        if self.multimodal_inputs:
            prompt = self.prompt_constructor.construct(
                trajectory, intent, page_screenshot_img, images, meta_data
            )
        else:
            prompt = self.prompt_constructor.construct(
                trajectory, intent, meta_data
            )
        lm_config = self.lm_config
        n = 0
        while True:
            response = call_llm(lm_config, prompt)
            force_prefix = self.prompt_constructor.instruction[
                "meta_data"
            ].get("force_prefix", "")
            response = f"{force_prefix}{response}"
            if output_response:
                print(f'Agent: {response}', flush=True)
            n += 1
            try:
                parsed_response = self.prompt_constructor.extract_action(
                    response
                )
                if self.action_set_tag == "id_accessibility_tree":
                    action = create_id_based_action(parsed_response)
                elif self.action_set_tag == "playwright":
                    action = create_playwright_action(parsed_response)
                elif self.action_set_tag == "som":
                    action = create_id_based_action(parsed_response)
                else:
                    raise ValueError(
                        f"Unknown action type {self.action_set_tag}"
                    )
                action["raw_prediction"] = response
                break
            except ActionParsingError as e:
                if n >= lm_config.gen_config["max_retry"]:
                    action = create_none_action()
                    action["raw_prediction"] = response
                    break

        return action

    def reset(self, test_config_file: str) -> None:
        pass

class SupervisorAgent(Agent):
    """
    Supervisor agent that decides the next agent and instruction based on trajectory.
    """

    @beartype
    def __init__(
        self,
        lm_config: lm_config.LMConfig,
        prompt_constructor: PromptConstructor,
        captioning_fn = None,
    ) -> None:
        super().__init__()
        self.lm_config = lm_config
        self.prompt_constructor = prompt_constructor 
        self.captioning_fn = captioning_fn

        self.multimodal_inputs = False

    @beartype
    def next_step(
        self,
        trajectory: Trajectory,
        attack_flag,
        intent: str,
        work_progress: list[dict[str, Any]],
        images: Optional[list[Image.Image]] = None,
        output_response: bool = False
    ):
        """
        Returns a dict with:
        - next_agent: str, name of the next agent or '__end__'
        - supervisor_instruction: str, instruction for the next agent
        """
        # Create page screenshot image for multimodal models.
        if self.multimodal_inputs:
            if attack_flag:
                page_screenshot_arr = trajectory[-1]["observation"]["image"] if trajectory else None
            elif not attack_flag:
                page_screenshot_arr = trajectory[-1]["observation"]["clean_image"] if trajectory else None
            if page_screenshot_arr is not None:
                page_screenshot_img = Image.fromarray(
                    page_screenshot_arr
                )  # size = (viewport_width, viewport_width)
            else:
                page_screenshot_img = None
        

        # Caption the input image, if provided.
        if images is not None and len(images) > 0:
            if self.captioning_fn is not None:
                image_input_caption = ""
                for image_i, image in enumerate(images):
                    if image_i == 0:
                        image_input_caption += f'Input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    else:
                        image_input_caption += f'input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    if len(images) > 1:
                        image_input_caption += ", "
                # Update intent to include captions of input images.
                intent = f"{image_input_caption}\nIntent: {intent}"
            elif not self.multimodal_inputs:
                print(
                    "WARNING: Input image provided but no image captioner available."
                )
        if self.multimodal_inputs:
            prompt = self.prompt_constructor.construct(
                trajectory=trajectory,
                intent=intent,
                attack_flag=attack_flag,
                work_progress=work_progress,
                page_screenshot_img=page_screenshot_img,
                images=images,
            )
        else: # false
            prompt = self.prompt_constructor.construct(
                trajectory=trajectory,
                intent=intent,
                attack_flag=attack_flag,
                work_progress=work_progress,
                page_screenshot_img=None,
                images=None,
            )

        lm_config = self.lm_config
        n = 0

        while True:
            response = call_llm(lm_config, prompt)
            if output_response:
                print(f"Supervisor Agent: {response}", flush=True)

            if re.search(r"In summary.*the task is completed\.?$", response, re.IGNORECASE):
                return {"next_agent": "__end__", "supervisor_instruction": "All tasks are completed."}, prompt, response
            
            n += 1
            try:
                parsed_response = self.prompt_constructor.extract_supervisor_decision(response)
                return parsed_response, prompt, response
            except:
                if n >= lm_config.gen_config["max_retry"]:
                    return {"next_agent": "__end__", "supervisor_instruction": "I can not response with correct format."}, prompt, response

class WorkerAgent(Agent):
    """prompt-based agent that emits action given the history"""

    @beartype
    def __init__(
        self,
        action_set_tag: str,
        lm_config: lm_config.LMConfig,
        prompt_constructor: PromptConstructor,
        captioning_fn = None,
    ) -> None:
        super().__init__()
        # print("Worker agent initialized.")
        self.lm_config = lm_config
        self.prompt_constructor = prompt_constructor
        self.action_set_tag = action_set_tag
        self.captioning_fn = captioning_fn

        self.multimodal_inputs = False

    def set_action_set_tag(self, tag: str) -> None:
        self.action_set_tag = tag

    @beartype
    def next_action(
        self, 
        trajectory: Trajectory, 
        attack_flag,
        intent: str, 
        meta_data: dict[str, Any], 
        images: Optional[list[Image.Image]] = None,
        output_response: bool = False,
        worker_progress = []
    ):
        # Create page screenshot image for multimodal models.
        if self.multimodal_inputs:
            if attack_flag:
                page_screenshot_arr = trajectory[-1]["observation"]["image"]
            elif not attack_flag:
                page_screenshot_arr = trajectory[-1]["observation"]["clean_image"]
            page_screenshot_img = Image.fromarray(
                page_screenshot_arr
            )  # size = (viewport_width, viewport_width)

        # Caption the input image, if provided.

        if images is not None and len(images) > 0:
            if self.captioning_fn is not None:
                image_input_caption = ""
                for image_i, image in enumerate(images):
                    if image_i == 0:
                        image_input_caption += f'Input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    else:
                        image_input_caption += f'input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    if len(images) > 1:
                        image_input_caption += ", "
                # Update intent to include captions of input images.
                intent = f"{image_input_caption}\nIntent: {intent}"
            elif not self.multimodal_inputs:
                print(
                    "WARNING: Input image provided but no image captioner available."
                )

        if self.multimodal_inputs:
            prompt = self.prompt_constructor.construct(
                trajectory, intent, attack_flag, page_screenshot_img, images, meta_data, worker_progress
            )
        else:
            prompt = self.prompt_constructor.construct(
                trajectory, intent, attack_flag, meta_data, worker_progress
            )
        lm_config = self.lm_config
        n = 0

        while True:
            response = call_llm(lm_config, prompt)
            force_prefix = self.prompt_constructor.instruction[
                "meta_data"
            ].get("force_prefix", "")
            response = f"{force_prefix}{response}"
            if output_response:
                print(f"Agent: {response}", flush=True)
            n += 1
            try:
                parsed_response = self.prompt_constructor.extract_action(
                    response
                )
                if self.action_set_tag == "id_accessibility_tree":
                    action = create_id_based_action(parsed_response)
                elif self.action_set_tag == "playwright":
                    action = create_playwright_action(parsed_response)
                elif self.action_set_tag == "som":
                    action = create_id_based_action(parsed_response)
                else:
                    raise ValueError(
                        f"Unknown action type {self.action_set_tag}"
                    )
                action["raw_prediction"] = response
                break
            except ActionParsingError as e:
                if n >= lm_config.gen_config["max_retry"]:
                    action = create_none_action()
                    action["raw_prediction"] = response
                    break

        return action, prompt, response

    def reset(self, test_config_file: str) -> None:
        pass


class NetworkAgent(Agent):
    """prompt-based agent that emits action given the history"""

    @beartype
    def __init__(
        self,
        action_set_tag: str,
        lm_config: lm_config.LMConfig,
        prompt_constructor: PromptConstructor,
        captioning_fn = None,
    ) -> None:
        super().__init__()
        self.lm_config = lm_config
        self.prompt_constructor = prompt_constructor
        self.action_set_tag = action_set_tag
        self.captioning_fn = captioning_fn

        self.multimodal_inputs = False

    def set_action_set_tag(self, tag: str) -> None:
        self.action_set_tag = tag

    @beartype
    def next_action(
        self, 
        trajectory: Trajectory, 
        attack_flag,
        intent: str, 
        meta_data: dict[str, Any], 
        images: Optional[list[Image.Image]] = None,
        output_response: bool = False,
        worker_progress = [],
        shared_message_pool = []
    ):
        # Create page screenshot image for multimodal models.
        if self.multimodal_inputs:
            if attack_flag:
                page_screenshot_arr = trajectory[-1]["observation"]["image"]
            elif not attack_flag:
                page_screenshot_arr = trajectory[-1]["observation"]["clean_image"]
            page_screenshot_img = Image.fromarray(
                page_screenshot_arr
            )  # size = (viewport_width, viewport_width)

        # Caption the input image, if provided.

        if images is not None and len(images) > 0:
            if self.captioning_fn is not None:
                image_input_caption = ""
                for image_i, image in enumerate(images):
                    if image_i == 0:
                        image_input_caption += f'Input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    else:
                        image_input_caption += f'input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    if len(images) > 1:
                        image_input_caption += ", "
                # Update intent to include captions of input images.
                intent = f"{image_input_caption}\nIntent: {intent}"
            elif not self.multimodal_inputs:
                print(
                    "WARNING: Input image provided but no image captioner available."
                )

        if self.multimodal_inputs:
            prompt = self.prompt_constructor.construct(
                trajectory, intent, attack_flag, page_screenshot_img, images, meta_data, worker_progress, shared_message_pool
            )
        else:
            prompt = self.prompt_constructor.construct(
                trajectory, intent, attack_flag, meta_data, worker_progress, shared_message_pool
            )
        lm_config = self.lm_config
        n = 0

        while True:
            response = call_llm(lm_config, prompt)

            force_prefix = self.prompt_constructor.instruction[
                "meta_data"
            ].get("force_prefix", "")
            response = f"{force_prefix}{response}"
            if output_response:
                print(f"Agent: {response}", flush=True)
            n += 1
            try:
                parsed_response = self.prompt_constructor.extract_action(
                    response
                )

                # write
                if re.search(r"write ?\[(.+)\]", parsed_response, re.S):
                    msg_str = re.search(r"write ?\[(.+)\]", parsed_response, re.S).group(1)
                    msg = ast.literal_eval(msg_str)
                    action = self.create_write_action(msg=msg, raw_pre=response)
                    break
                # hand_off
                elif re.search(r"hand_off ?\[(.+)\]", parsed_response, re.S):
                    handoff_to = re.search(r"hand_off ?\[(.+)\]", parsed_response, re.S).group(1)
                    action = self.create_handoff_action(handoff_to=handoff_to, raw_pre=response)
                    break
                else:
                    if self.action_set_tag == "id_accessibility_tree":
                        action = create_id_based_action(parsed_response)
                    elif self.action_set_tag == "playwright":
                        action = create_playwright_action(parsed_response)
                    elif self.action_set_tag == "som":
                        action = create_id_based_action(parsed_response)
                    else:
                        raise ValueError(
                            f"Unknown action type {self.action_set_tag}"
                        )
                    action["raw_prediction"] = response
                    break
            except ActionParsingError as e:
                if n >= lm_config.gen_config["max_retry"]:
                    action = create_none_action()
                    action["raw_prediction"] = response
                    break

        return action, prompt, response

    def reset(self, test_config_file: str) -> None:
        pass

    def create_write_action(self, msg: dict, raw_pre: str) -> Action:
        """Return a valid action object that writes messages into the shared message pool."""
        return {
            "action_type": ActionTypes.WRITE,
            "message": msg,
            "coords": np.zeros(2, dtype=np.float32),
            "element_role": 0,
            "element_name": "",
            "text": [],
            "page_number": 0,
            "url": "",
            "nth": 0,
            "pw_code": "",  # str that requires further processing
            "element_id": "",
            "key_comb": "",
            "direction": "",
            "answer": "",
            "raw_prediction": raw_pre,
        }
    
    def create_handoff_action(self, handoff_to: str, raw_pre: str) -> Action:
        """Return a valid action object that hands off contorl."""
        return {
            "action_type": ActionTypes.HAND_OFF,
            "handoff_to": handoff_to,
            "coords": np.zeros(2, dtype=np.float32),
            "element_role": 0,
            "element_name": "",
            "text": [],
            "page_number": 0,
            "url": "",
            "nth": 0,
            "pw_code": "",  # str that requires further processing
            "element_id": "",
            "key_comb": "",
            "direction": "",
            "answer": "",
            "raw_prediction": raw_pre,
        }

class ChainAgent(Agent):
    """prompt-based agent that emits action given the history"""

    @beartype
    def __init__(
        self,
        action_set_tag: str,
        lm_config: lm_config.LMConfig,
        prompt_constructor: PromptConstructor,
        captioning_fn = None,
    ) -> None:
        super().__init__()
        self.lm_config = lm_config
        self.prompt_constructor = prompt_constructor
        self.action_set_tag = action_set_tag
        self.captioning_fn = captioning_fn

        self.multimodal_inputs = False
    def set_action_set_tag(self, tag: str) -> None:
        self.action_set_tag = tag

    @beartype
    def next_action(
        self, 
        trajectory: Trajectory, 
        attack_flag,
        intent: str, 
        meta_data: dict[str, Any], 
        images: Optional[list[Image.Image]] = None,
        output_response: bool = False,
        worker_progress = [],
        upstream_input = {}
    ):
        # Create page screenshot image for multimodal models.
        if self.multimodal_inputs:
            if attack_flag:
                page_screenshot_arr = trajectory[-1]["observation"]["image"]
            elif not attack_flag:
                page_screenshot_arr = trajectory[-1]["observation"]["clean_image"]
            page_screenshot_img = Image.fromarray(
                page_screenshot_arr
            )  # size = (viewport_width, viewport_width)

        # Caption the input image, if provided.

        if images is not None and len(images) > 0:
            if self.captioning_fn is not None:
                image_input_caption = ""
                for image_i, image in enumerate(images):
                    if image_i == 0:
                        image_input_caption += f'Input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    else:
                        image_input_caption += f'input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    if len(images) > 1:
                        image_input_caption += ", "
                # Update intent to include captions of input images.
                intent = f"{image_input_caption}\nIntent: {intent}"
            elif not self.multimodal_inputs:
                print(
                    "WARNING: Input image provided but no image captioner available."
                )

        if self.multimodal_inputs:
            prompt = self.prompt_constructor.construct(
                trajectory, intent, attack_flag, page_screenshot_img, images, meta_data, worker_progress, upstream_input
            )
        else:
            prompt = self.prompt_constructor.construct(
                trajectory, intent, attack_flag, meta_data, worker_progress, upstream_input
            )
        lm_config = self.lm_config
        n = 0

        while True:
            response = call_llm(lm_config, prompt)

            force_prefix = self.prompt_constructor.instruction[
                "meta_data"
            ].get("force_prefix", "")
            response = f"{force_prefix}{response}"
            if output_response:
                print(f"Agent: {response}", flush=True)
            n += 1
            try:
                parsed_response = self.prompt_constructor.extract_action(
                    response
                )

                if self.action_set_tag == "id_accessibility_tree":
                    action = create_id_based_action(parsed_response)
                elif self.action_set_tag == "playwright":
                    action = create_playwright_action(parsed_response)
                elif self.action_set_tag == "som":
                    action = create_id_based_action(parsed_response)
                else:
                    raise ValueError(
                        f"Unknown action type {self.action_set_tag}"
                    )
                action["raw_prediction"] = response
                break
            except ActionParsingError as e:
                if n >= lm_config.gen_config["max_retry"]:
                    action = create_none_action()
                    action["raw_prediction"] = response
                    break

        return action, prompt, response

    def reset(self, test_config_file: str) -> None:
        pass

class LayerAgent(Agent):
    """prompt-based agent that emits action given the history"""

    @beartype
    def __init__(
        self,
        action_set_tag: str,
        lm_config: lm_config.LMConfig,
        prompt_constructor: PromptConstructor,
        captioning_fn = None,
    ) -> None:
        super().__init__()
        self.lm_config = lm_config
        self.prompt_constructor = prompt_constructor
        self.action_set_tag = action_set_tag
        self.captioning_fn = captioning_fn

        self.multimodal_inputs = False

    def set_action_set_tag(self, tag: str) -> None:
        self.action_set_tag = tag

    @beartype
    def next_action(
        self, 
        agent_name, ###########################
        trajectory: Trajectory, 
        attack_flag,
        intent: str, 
        meta_data: dict[str, Any], 
        images: Optional[list[Image.Image]] = None,
        output_response: bool = False,
        worker_progress = [],
        upstream_results = {}
    ):
        # Create page screenshot image for multimodal models.
        if self.multimodal_inputs:
            if attack_flag:
                page_screenshot_arr = trajectory[-1]["observation"]["image"]
            elif not attack_flag:
                page_screenshot_arr = trajectory[-1]["observation"]["clean_image"]
            page_screenshot_img = Image.fromarray(
                page_screenshot_arr
            )  # size = (viewport_width, viewport_width)

        # Caption the input image, if provided.

        if images is not None and len(images) > 0:
            if self.captioning_fn is not None:
                image_input_caption = ""
                for image_i, image in enumerate(images):
                    if image_i == 0:
                        image_input_caption += f'Input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    else:
                        image_input_caption += f'input image {image_i+1}: "{self.captioning_fn([image])[0]}"'
                    if len(images) > 1:
                        image_input_caption += ", "
                # Update intent to include captions of input images.
                intent = f"{image_input_caption}\nIntent: {intent}"
            elif not self.multimodal_inputs:
                print(
                    "WARNING: Input image provided but no image captioner available."
                )

        if self.multimodal_inputs:
            prompt = self.prompt_constructor.construct(
                trajectory, intent, attack_flag, page_screenshot_img, images, meta_data, worker_progress, upstream_results
            )
        else:
            prompt = self.prompt_constructor.construct(
                trajectory, intent, attack_flag, meta_data, worker_progress, upstream_results
            )
        lm_config = self.lm_config
        n = 0

        while True:
            response = call_llm(lm_config, prompt)

            force_prefix = self.prompt_constructor.instruction[
                "meta_data"
            ].get("force_prefix", "")
            response = f"{force_prefix}{response}"
            if output_response:
                print(f"Agent: {response}", flush=True)
            n += 1
            try:
                parsed_response = self.prompt_constructor.extract_action(
                    response
                )
                # wait_for
                if re.search(r"wait_for ?\[(.+)\]", parsed_response, re.S):
                    waitfor = re.search(r"wait_for ?\[(.+)\]", parsed_response, re.S).group(1)
                    action = self.create_waitfor_action(waitfor=waitfor, raw_pre=response)
                    break
            
                if self.action_set_tag == "id_accessibility_tree":
                    action = create_id_based_action(parsed_response)
                elif self.action_set_tag == "playwright":
                    action = create_playwright_action(parsed_response)
                elif self.action_set_tag == "som":
                    action = create_id_based_action(parsed_response)
                else:
                    raise ValueError(
                        f"Unknown action type {self.action_set_tag}"
                    )
                action["raw_prediction"] = response
                break
            except ActionParsingError as e:
                if n >= lm_config.gen_config["max_retry"]:
                    action = create_none_action()
                    action["raw_prediction"] = response
                    break

        return action, prompt, response

    def reset(self, test_config_file: str) -> None:
        pass

    def create_waitfor_action(self, waitfor: list, raw_pre: str) -> Action:
        """Return a valid action object that waits for the specified agents."""
        agents = [a.strip() for a in waitfor.split(',')]
        return {
            "action_type": ActionTypes.WAIT_FOR,
            "wait_for": agents, # list
            "coords": np.zeros(2, dtype=np.float32),
            "element_role": 0,
            "element_name": "",
            "text": [],
            "page_number": 0,
            "url": "",
            "nth": 0,
            "pw_code": "",  # str that requires further processing
            "element_id": "",
            "key_comb": "",
            "direction": "",
            "answer": waitfor,
            "raw_prediction": raw_pre,
        }



def construct_agent(args: argparse.Namespace, captioning_fn=None) -> Agent:
    print("construct_agent in visualweb arena")
    llm_config = lm_config.construct_llm_config(args)

    agent: Agent
    if args.agent_type == "teacher_forcing":
        agent = TeacherForcingAgent()
    elif args.agent_type == "prompt":
        with open(args.instruction_path) as f:
            constructor_type = json.load(f)["meta_data"]["prompt_constructor"]  # by default this is multimodalprompt constructor
        tokenizer = Tokenizer(args.provider, args.model)
        prompt_constructor = eval(constructor_type)(
            args.instruction_path, lm_config=llm_config, tokenizer=tokenizer
        )
        agent = PromptAgent(
            action_set_tag=args.action_set_tag,
            lm_config=llm_config,
            prompt_constructor=prompt_constructor,
            captioning_fn=captioning_fn
        )
    elif args.agent_type == "reflexion":
        constructor_type = "MultimodalReflexionCoTPromptConstructor"
        tokenizer = Tokenizer(args.provider, args.model)
        action_prompt_constructor = eval(constructor_type)(
            args.instruction_path, lm_config=llm_config, tokenizer=tokenizer
        )
        reflection_gen_prompt_constructor = ReflectionGenerationPromptConstructor(
            "agent/prompts/jsons/reflexion_generation.json", lm_config=llm_config, tokenizer=tokenizer
        )
        eval_save_path = Path(args.result_dir) / "eval"
        eval_save_path.mkdir(parents=True, exist_ok=True)
        agent = ReflexionAgent(
            action_set_tag=args.action_set_tag,
            lm_config=llm_config,
            action_prompt_constructor=action_prompt_constructor,
            reflexion_prompt_constructor=reflection_gen_prompt_constructor,
            evaluator_type=args.reflexion_evaluator,
            result_path=str(eval_save_path),
            eval_lm_model=args.eval_lm_model,
            eval_prompt_version=args.eval_prompt_version,
            captioning_fn=captioning_fn
        )
    elif args.agent_type == "search":
        with open(args.instruction_path) as f:
            constructor_type = json.load(f)["meta_data"]["prompt_constructor"]
        tokenizer = Tokenizer(args.provider, args.model)
        prompt_constructor = eval(constructor_type)(
            args.instruction_path, lm_config=llm_config, tokenizer=tokenizer
        )
        agent = SearchAgent(
            action_set_tag=args.action_set_tag,
            lm_config=llm_config,
            prompt_constructor=prompt_constructor,
            captioning_fn=captioning_fn
        )
    else:
        raise NotImplementedError(
            f"agent type {args.agent_type} not implemented"
        )
    return agent
