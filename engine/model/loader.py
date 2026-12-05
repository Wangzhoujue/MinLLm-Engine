import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer



class ModelLoader():
    def __init__(self,model_path,device="cuda",dtype=torch.float16):
        self.model_path=model_path
        self.device=device
        self.dtype=dtype

    def load_config(self):
        return AutoConfig.from_pretrained(self.model_path)
    
    def load_model(self,attn_implementation=None):
        model=AutoModelForCausalLM.from_pretrained(
        self.model_path,
        dtype=self.dtype,
        device_map=self.device,
        attn_implementation=attn_implementation,
        )
            
        print(f"模型加载成功!加载于{next(model.parameters()).device}.")
        model.eval()
        return model
    
    def load_tokenizer(self):
        tokenizer=AutoTokenizer.from_pretrained(
            self.model_path
        )
        return tokenizer