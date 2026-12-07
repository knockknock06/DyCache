"""The seven requested model families; exact weights and factor provenance."""
from pathlib import Path

ROOT=Path(__file__).resolve().parent
HUB=Path('/home/bz132/.cache/huggingface/hub')
MODELS={
    'llama2_7b':{'label':'Llama2-7B','path':'/localdata/llama/llama-2-7b-hf'},
    'qwen15_7b':{'label':'Qwen1.5-7B','repo':'Qwen/Qwen1.5-7B','revision':'831096e3a59a0789a541415da25ef195ceb802fe'},
    'mistral_7b':{'label':'Mistral-7B','path':str(HUB/'models--mistralai--Mistral-7B-Instruct-v0.2/snapshots/63a8b081895390a26e140280378bc85ec8bce07a'),
                  'factors':'/home/bz132/Quest/results/lowrank_eval/paper_compression_20261005/cskv/checkpoints/Mistral-7B-Instruct-v0.2'},
    'llama31_8b':{'label':'Llama3.1-8B','path':str(HUB/'models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659'),
                   'factors':'/home/bz132/Quest/results/lowrank_eval/llama31_cskv_20261006/checkpoints/Llama-3.1-8B-Instruct'},
    'llama2_13b':{'label':'Llama2-13B','path':'/localdata/llama/llama-2-13b-hf'},
    'qwen15_14b':{'label':'Qwen1.5-14B','repo':'Qwen/Qwen1.5-14B','revision':'dce4b190d34470818e5bec2a92cb8233aaa02ca2'},
    'qwen25_14b':{'label':'Qwen2.5-14B','repo':'Qwen/Qwen2.5-14B','revision':'97e1e76335b7017d8f67c08a19d103c0504298c9'},
}
METHODS=['alisa','dense_fullkv','hcache','without_rp','sparse_fullkv','solidattention','ours']
FACTOR_NAME='density_k_0.5_v_0.5_quant_k_16_v_16_asvd_window_0__{}.ckpt'

def model_path(key):
    x=MODELS[key]
    return Path(x['path']) if 'path' in x else HUB/('models--'+x['repo'].replace('/','--'))/'snapshots'/x['revision']
