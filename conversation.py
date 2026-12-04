"""
A class which takes a conversation from a streamed huggingface dataset and reformats it for searching, then uses regex templates to search for relevant conversations.
"""

import re
import logging
import copy

from utils import select_relevant_templates

module_logger = logging.getLogger(__name__)

# Compiled templates, keyed by id() of the raw template dict. The raw dict is kept
# alive alongside the compiled version so its id can't be reused by another object.
_COMPILED_CACHE = {}


def _compile_templates(template_info: dict) -> dict:
    """Prune (on a copy, since select_relevant_templates mutates in place) and compile a template
    dict, recursing into nested template dicts. Done once per template, not once per turn."""
    info = select_relevant_templates(copy.deepcopy(template_info))

    templates = {}
    for name, phrases in info["templates"].items():
        if isinstance(phrases, dict):
            templates[name] = _compile_templates(phrases)
        else:
            templates[name] = [re.compile(p, flags=re.I) for p in phrases]

    return {
        "templates": templates,
        # only the *required* sets gate a match; optional_sets categories are still
        # searched (select_relevant_templates keeps them) and reported if they hit in the window
        "sets": {set_name: set(info[set_name]) for set_name in info["sets"]},
        "tolerance": info.get("tolerance", 0),
    }

def _get_compiled(template_info: dict) -> dict:
    key = id(template_info)
    if key not in _COMPILED_CACHE:
        _COMPILED_CACHE[key] = (template_info, _compile_templates(template_info))
    return _COMPILED_CACHE[key][1]


class FormattedConversation:
    ''' Class which takes a raw conversation from the dataset and reformats it for searching, with each turn within the conversation cleaned of newlines, tabs and quotes. Also stores the conversation ID, model, language, country and hashed IP if available.
    
    Attributes:
        country (str): The country associated with the conversation (if available).
        id (str): The unique identifier for the conversation.
        ip (str): The hashed IP address associated with the conversation (if available).
        language (str): The language of the conversation.
        model (str): The model used in the conversation.
        clean_conv (list): A list of dictionaries representing the cleaned conversation turns.
        
    Methods:
        match_phrase(templates, turn_limit=None): Searches through the conversation for matches to provided templates, returning a dictionary of matches if found, or False if not. If turn_limit is provided, it will also return False if any user turn exceeds the limit.
    '''
    def __init__(self,example,dataset):

        if dataset == "wildchat":
            self.country = example["country"]
            self.id = example["conversation_hash"]
            self.ip = example["hashed_ip"]

        elif dataset == "lmsys-chat":
            self.country = None
            self.id = example["conversation_id"]
            self.ip = None
        
        self.language = example["language"]
        self.model = example["model"]

        self.clean_conv = example["conversation"]

    @staticmethod
    def _first_match(patterns, content):
        for pattern in patterns:
            match = re.search(pattern, content)
            if match:
                return match.group(0)
        return None

    def _search(self, compiled: dict, user_turns: list):
        templates = compiled["templates"]
        sets = compiled["sets"]
        tolerance = compiled["tolerance"]

        hits = {name: [] for name in templates}

        ## search through nested templates only once per conversation
        for name, sub in templates.items():
            if isinstance(sub, dict):
                sub_hits = self._search(sub, user_turns)
                if sub_hits:
                    nested_match, end = sub_hits
                    hits[name].append((end, nested_match))

        for k, (turn_idx, content) in enumerate(user_turns):
            for name, patterns in templates.items():
                if isinstance(patterns, dict):
                    continue  # nested templates already handled
                hit = self._first_match(patterns, content)
                if hit is not None:
                    hits[name].append((k, (hit, f"turn_{turn_idx}")))
            lo = k - tolerance
            in_window = {name: next((value for ordinal, value in found if lo <= ordinal <= k), None) for name, found in hits.items()}
            if all(any(in_window[name] is not None for name in sets[set_name]) for set_name in sets):
                return {name: (value if value is not None else False) for name, value in in_window.items()}, k

        return None


    def match_phrase(self,template_info: dict, turn_len_limit: int = None, conv_len_limit: int = None) -> dict:
        '''Function which searches through the conversation for a match to any of the provided templates, returning a dictionary of the matches if found, or False if not. If turn_limit is provided, will also return False if any user turn exceeds the limit.
        
        Parameters:
            template_info (dict): A dictionary which contains a dictionary of templates to search for, where keys are template names and values are lists of phrases to match, and two lists of template names to check for matches in the conversation.
            turn_limit (int, optional): The maximum length of a single user turn in the conversation. If any user turn exceeds this limit, the function will return false.
            
        Returns:
            dict or bool: A dictionary of matches if found, or False if not.'''    
        #print(template_info)    
        compiled = _get_compiled(template_info)

        user_turns = []
        for i, turn in enumerate(self.clean_conv):
            if conv_len_limit is not None and i >= conv_len_limit:
                break
            if turn["role"] == "user":
                content = turn["content"]
                if turn_len_limit is not None and len(content) > turn_len_limit:
                    content = content[:turn_len_limit]
                user_turns.append((i, content))

        result = self._search(compiled, user_turns)
        if result is None:
            return False

        self.conversation = {f"turn_{i}": turn["content"] for i, turn in enumerate(self.clean_conv)}
        return result[0]