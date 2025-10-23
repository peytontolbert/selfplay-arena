from typing import List, Dict, Any, Tuple, Optional
import sys, io, re, json, math, statistics, itertools, functools, copy, random
import torch
from collections import Counter
from modules.hf_client import HFClient  # type: ignore
from modules.utils.prompt_logger import get_prompt_logger  # type: ignore
from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
from transformers.generation.logits_process import (  # type: ignore
    LogitsProcessor,
    LogitsProcessorList,
)
from modules.adapter_cache import AdapterCache  # type: ignore
import os
import subprocess
import shlex
from pathlib import Path
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, TimeoutError


