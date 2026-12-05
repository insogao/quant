import json,shutil,subprocess,threading,time
import numpy as np
import torch
from .loading import prefetch,cpu_batch
from .common import CODE,write_json,budget
from .model import L4
from . import pilot

def run(store):
    raise RuntimeError('Retired microstep benchmark; use engineering_v2.production_profile')

def compare(store,path=None,version='initial'):
    raise RuntimeError('Retired microstep benchmark; use engineering_v2.production_profile')
